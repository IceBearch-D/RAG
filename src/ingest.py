"""知识库文档解析、切块、索引建立和生命周期管理。

主要职责：
1. 解析 PDF、DOCX、Excel、TXT 和 Markdown 等文件，并尽可能保留 page、
   section、filename 等 provenance；
2. 执行 Parent-Child 切分，把 parent 文本写入 DocStore，把 child 文本
   同时写入 Chroma Dense Index 和本地 BM25 Index；
3. 使用原始文件 hash 判断 Create、Update 或 unchanged，避免重复 Embedding；
4. 通过 document_registry 维护稳定 document_id、版本、更新时间和 chunk 列表；
5. 删除文件时同步清理 Chroma、BM25、DocStore 和 registry；
6. 提供 ``check_integrity`` 与 ``rebuild_indexes`` 检查或修复索引。

本模块会产生本地持久化文件和向量数据库写入，不能在单元测试导入时自动
执行。实际入库入口是 ``setup_ingestion_pipeline``。
"""
import os
import uuid
import hashlib
import json
import re
from datetime import datetime, timezone
import chromadb
import ollama
import jieba
from pypdf import PdfReader
from config import *
from logger import logger


def tokenize_for_bm25(text: str) -> list[str]:
    """使用 jieba 处理中文，同时保留英文、数字和中文单字词。"""
    return [token.strip().lower() for token in jieba.lcut(text) if token.strip()]


def _source_metadata(text: str, chunk: str, page_ranges: list[tuple[int, int, int]], search_from: int = 0):
    """根据 chunk 在原始文本中的位置推导 PDF 页码和可靠的标题段落。"""
    position = text.find(chunk, search_from)
    if position < 0:
        position = text.find(chunk)
    end_position = position + len(chunk) if position >= 0 else position
    pages = [str(page) for start, end, page in page_ranges
             if position < end and end_position > start]
    section_match = re.search(r"={5,}\s*\n(.*?)\n={5,}", chunk, flags=re.DOTALL)
    section = section_match.group(1).strip() if section_match else ""
    next_cursor = end_position if end_position >= 0 else search_from
    return ",".join(dict.fromkeys(pages)), section, next_cursor


def _load_bm25_index():
    if not os.path.exists(BM25_INDEX_PATH):
        return {"version": 1, "documents": {}}
    try:
        with open(BM25_INDEX_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if "documents" in data else {"version": 1, "documents": {}}
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"BM25 索引读取失败，将重建索引: {e}")
        return {"version": 1, "documents": {}}


def _save_bm25_index(index):
    os.makedirs(STORE_DIR, exist_ok=True)
    with open(BM25_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)


def _remove_filename_from_indexes(filename, collection, docstore=None):
    # Collect old parent IDs before deleting children so shared parents are preserved.
    """同步删除指定文件的 Dense、BM25 和无效父文档记录。"""
    existing = collection.get(where={"filename": filename}, include=["metadatas"])
    old_parent_ids = {
        meta.get("doc_id") for meta in (existing.get("metadatas") or [])
        if meta and meta.get("doc_id")
    }
    bm25_index = _load_bm25_index()
    old_parent_ids.update(
        item.get("parent_id", item.get("doc_id"))
        for item in bm25_index["documents"].values()
        if item.get("filename") == filename and item.get("parent_id", item.get("doc_id"))
    )
    if existing.get("ids"):
        collection.delete(ids=existing["ids"])

    bm25_index["documents"] = {
        chunk_id: item for chunk_id, item in bm25_index["documents"].items()
        if item.get("filename") != filename
    }
    _save_bm25_index(bm25_index)

    if docstore is not None and old_parent_ids:
        remaining = collection.get(include=["metadatas"])
        remaining_parent_ids = {
            meta.get("doc_id") for meta in (remaining.get("metadatas") or [])
            if meta and meta.get("doc_id")
        }
        remaining_parent_ids.update(
            item.get("parent_id", item.get("doc_id"))
            for item in bm25_index["documents"].values()
            if item.get("parent_id", item.get("doc_id"))
        )
        for parent_id in old_parent_ids - remaining_parent_ids:
            docstore.pop(parent_id, None)

def compute_md5(text: str) -> str:
    """计算文本的 MD5 摘要作为唯一 ID"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def compute_file_hash(file_path: str) -> str:
    """使用文件原始 bytes 计算 hash，避免解析器差异影响幂等判断。"""
    digest = hashlib.sha256()
    with open(file_path, "rb") as file_obj:
        for block in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_document_registry():
    if not os.path.exists(DOCUMENT_REGISTRY_PATH):
        return {"version": 1, "documents": {}}
    try:
        with open(DOCUMENT_REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if "documents" in data else {"version": 1, "documents": {}}
    except (OSError, json.JSONDecodeError) as error:
        logger.warning(f"Document registry 读取失败，将重新建立: {error}")
        return {"version": 1, "documents": {}}


def _save_document_registry(registry):
    os.makedirs(STORE_DIR, exist_ok=True)
    with open(DOCUMENT_REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)


def _stable_document_id(filename):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rag-document:{filename}"))

import re

def split_text(text: str, chunk_size: int, chunk_overlap: int):
    """Split text while preserving structure boundaries and overlap context.

    The function returns text chunks only; source page and section metadata are
    inferred by the ingestion layer from each chunk's position in the source.
    """
    """
    高级文本切分器（方案1加强版）
    - 按标点符号/换行符保证语义完整
    - 强制绑定特殊格式的一级标题（如 ==== 标题 ====）与其下文，绝不分离
    """
    # 1. 正则匹配标题块
    # 匹配模式：连续的 = 号（至少5个），换行，标题内容，换行，连续的 = 号
    # 使用 () 捕获组，使得 re.split 会把匹配到的标题原样保留在分割列表中
    header_pattern = r'([=]{5,}\s*\n.*?\n[=]{5,}\s*\n?)'
    
    # 按照标题将文章初步拆开
    raw_parts = re.split(header_pattern, text)
    
    # 2. 将全文本转化为结构化的 Token 列表
    tokens = []
    for part in raw_parts:
        if not part.strip():
            continue
            
        # 判断当前块是不是我们要保护的“标题块”
        if re.match(r'^[=]{5,}', part.strip()):
            tokens.append({"type": "header", "text": part})
        else:
            # 普通文本，按正常语义(句号/问号/叹号/换行)切分成句子
            sentences = re.split(r'(?<=[。！？\n])', part)
            for s in sentences:
                if s.strip():
                    tokens.append({"type": "sentence", "text": s})

    # 3. 滑动窗口打包 (贪心装箱)
    chunks = []
    current_chunk_tokens = []
    current_length = 0
    
    i = 0
    while i < len(tokens):
        token = tokens[i]
        token_text = token["text"]
        token_len = len(token_text)
        
        # 【核心魔法】：如果遇到标题，强制和它的正文绑定！
        if token["type"] == "header":
            current_chunk_tokens.append(token)
            current_length += token_len
            
            # 向下预读，强制把紧跟在标题后面的正文塞进来
            i += 1
            while i < len(tokens):
                next_token = tokens[i]
                current_chunk_tokens.append(next_token)
                current_length += len(next_token["text"])
                
                # 只要吃到了一句真正的正文内容，说明标题已经“有伴儿”了，停止预读
                if next_token["type"] == "sentence" and next_token["text"].strip():
                    break
                i += 1
            i += 1
            continue

        # 【常规逻辑】：普通句子的打包与 Overlap
        if current_length + token_len > chunk_size and current_length > 0:
            # 容量满了，把当前箱子里的所有 Token 拼成字符串，封箱入库
            chunk_str = "".join([t["text"] for t in current_chunk_tokens])
            chunks.append(chunk_str.strip())
            
            # 计算 Overlap（重叠区），把箱底的一小部分内容留给下一个箱子
            overlap_length = 0
            overlap_tokens = []
            
            # 从后往前拿（这个倒序遍历极其巧妙，后面会解释为什么它天然保护标题）
            for t in reversed(current_chunk_tokens):
                if overlap_length + len(t["text"]) <= chunk_overlap:
                    overlap_tokens.insert(0, t)
                    overlap_length += len(t["text"])
                else:
                    break
                    
            # 开启新箱子：带有上一轮 overlap 的尾巴 + 当前新进来的句子
            current_chunk_tokens = overlap_tokens + [token]
            current_length = overlap_length + token_len
        else:
            # 容量还没满，继续往箱子里装句子
            current_chunk_tokens.append(token)
            current_length += token_len
            
        i += 1

    # 4. 把最后剩下的小尾巴收尾
    if current_chunk_tokens:
        chunk_str = "".join([t["text"] for t in current_chunk_tokens])
        if chunk_str.strip():
            chunks.append(chunk_str.strip())
            
    return chunks

def get_all_files():
    """获取目前在知识库（docstore）中已存储的所有文件名列表"""
    docstore_path = os.path.join(STORE_DIR, "docstore.json")
    if not os.path.exists(docstore_path):
        return []
    try:
        # 因为在更新流程中，docstore 存的是 doc_id -> parent_chunk
        # 但我们之前更新了 metadata 存 filename，但在 docstore 并没有显式记录 filename
        # 我们可以通过 chromadb collection 去获取所有不同的 filename
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
        data = collection.get(include=["metadatas"])
        if not data or not data.get("metadatas"):
            return []
        
        filenames = set()
        for meta in data["metadatas"]:
            if meta and "filename" in meta:
                filenames.add(meta["filename"])
        return list(filenames)
    except Exception as e:
        logger.error(f"获取知识库文件列表失败: {e}")
        return []

def delete_file(filename: str):
    """Idempotently remove one filename from Chroma, BM25, DocStore and registry."""
    """从 chroma DB 中删除属于某个文件的所有向量"""
    try:
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
        # 根据 metadata 过滤并删除
        docstore_path = os.path.join(STORE_DIR, "docstore.json")
        docstore = {}
        if os.path.exists(docstore_path):
            with open(docstore_path, "r", encoding="utf-8") as f:
                docstore = json.load(f)
        registry = _load_document_registry()
        _remove_filename_from_indexes(filename, collection, docstore)
        os.makedirs(STORE_DIR, exist_ok=True)
        with open(docstore_path, "w", encoding="utf-8") as f:
            json.dump(docstore, f, ensure_ascii=False)
        registry["documents"].pop(filename, None)
        _save_document_registry(registry)
        # 注意：这里我们为了简便，暂不清理 docstore.json 里残留的 parent_chunks，
        # 因为向量数据库里已经没有它们，也就搜不出来了。如果想严格清理需要从 collection.get 里提取 doc_id 并从 docstore.json 里弹出。
        logger.info(f"✅ 文件 {filename} 的向量已从数据库中删除！")
        return True
    except Exception as e:
        logger.error(f"删除失败: {e}")
        return False


def check_integrity(repair=False):
    """Check parent references across stores and optionally remove orphan records."""
    """检查 Vector Store、BM25、DocStore 的引用关系，并可清理孤儿 parent。"""
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    docstore_path = os.path.join(STORE_DIR, "docstore.json")
    docstore = {}
    if os.path.exists(docstore_path):
        with open(docstore_path, "r", encoding="utf-8") as f:
            docstore = json.load(f)
    vector_data = collection.get(include=["metadatas"])
    vector_ids = vector_data.get("ids") or []
    vector_metadatas = vector_data.get("metadatas") or []
    vector_parent_ids = {
        meta.get("doc_id") for meta in vector_metadatas
        if meta and meta.get("doc_id")
    }
    vector_orphans = sorted(parent_id for parent_id in vector_parent_ids if parent_id not in docstore)
    vector_orphan_ids = [
        chunk_id for chunk_id, meta in zip(vector_ids, vector_metadatas)
        if meta and meta.get("doc_id") not in docstore
    ]
    bm25_index = _load_bm25_index()
    bm25_parent_ids = {
        item.get("parent_id", item.get("doc_id"))
        for item in bm25_index["documents"].values()
        if item.get("parent_id", item.get("doc_id"))
    }
    bm25_orphans = sorted(parent_id for parent_id in bm25_parent_ids if parent_id not in docstore)
    bm25_orphan_ids = [
        chunk_id for chunk_id, item in bm25_index["documents"].items()
        if item.get("parent_id", item.get("doc_id")) not in docstore
    ]
    referenced_parent_ids = vector_parent_ids | bm25_parent_ids
    orphan_parents = sorted(parent_id for parent_id in docstore if parent_id not in referenced_parent_ids)

    if repair:
        if vector_orphan_ids:
            collection.delete(ids=vector_orphan_ids)
        if bm25_orphan_ids:
            for chunk_id in bm25_orphan_ids:
                bm25_index["documents"].pop(chunk_id, None)
            _save_bm25_index(bm25_index)
        if orphan_parents:
            for parent_id in orphan_parents:
                docstore.pop(parent_id, None)
            with open(docstore_path, "w", encoding="utf-8") as f:
                json.dump(docstore, f, ensure_ascii=False)
        if vector_orphan_ids or bm25_orphan_ids or orphan_parents:
            return check_integrity(repair=False)

    result = {
        "vector_count": len(vector_data.get("ids") or []),
        "bm25_count": len(bm25_index["documents"]),
        "docstore_count": len(docstore),
        "vector_orphan_parents": vector_orphans,
        "bm25_orphan_parents": bm25_orphans,
        "orphan_docstore_parents": orphan_parents,
        "healthy": not vector_orphans and not bm25_orphans and not orphan_parents,
    }
    logger.info(f"Knowledge base integrity: {result}")
    return result


def rebuild_bm25_index():
    """Rebuild the sparse index from the current Chroma documents."""
    """从 Chroma 当前记录重建 BM25；若 DocStore 缺失 parent，会在 integrity 中报告。"""
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    data = collection.get(include=["documents", "metadatas"])
    rebuilt = {"version": 1, "documents": {}}
    for chunk_id, text, meta in zip(
        data.get("ids") or [], data.get("documents") or [], data.get("metadatas") or []
    ):
        meta = meta or {}
        rebuilt["documents"][chunk_id] = {
            **meta,
            "doc_id": meta.get("doc_id", meta.get("parent_id", "")),
            "parent_id": meta.get("parent_id", meta.get("doc_id", "")),
            "text": text or "",
            "tokens": tokenize_for_bm25(text or ""),
        }
    _save_bm25_index(rebuilt)
    logger.info(f"BM25 index rebuilt from Chroma: {len(rebuilt['documents'])} chunks")
    return check_integrity()


def rebuild_indexes():
    """损坏时的轻量 rebuild 入口，目前重建 BM25 并执行完整性检查。"""
    return rebuild_bm25_index()

def setup_ingestion_pipeline(file_path: str, filename: str = "unknown"):
    """
    文档处理流：读取 -> 父子切分 -> 向量化导入 (纯原生 Ollama + Chroma 实现)
    """
    logger.info(f"正在加载文档: {file_path} ({filename})")
    file_hash = compute_file_hash(file_path)
    registry = _load_document_registry()
    previous = registry["documents"].get(filename)
    if previous and previous.get("file_hash") == file_hash:
        logger.info(f"文件 {filename} 内容未变化，跳过 Embedding 和索引重建")
        check_integrity()
        return previous
    # Keep the file-level ID stable across content updates; increment only its version.
    document_id = previous.get("document_id") if previous else _stable_document_id(filename)
    document_version = int(previous.get("document_version", 0)) + 1 if previous else 1
    update_time = datetime.now(timezone.utc).isoformat()
    text_content = ""
    page_ranges = []
    ext = filename.lower().split('.')[-1]
    file_type = ext or "unknown"
    upload_time = update_time
    
    # PDF character ranges allow later chunks to retain their original page number.
    if ext == "pdf":
        reader = PdfReader(file_path)
        for page_number, page in enumerate(reader.pages, 1):
            page_text = page.extract_text() or ""
            start = len(text_content)
            text_content += page_text + "\n"
            page_ranges.append((start, len(text_content), page_number))
    elif ext in ["doc", "docx"]:
        try:
            import docx
            doc = docx.Document(file_path)
            text_content = "\n".join([para.text for para in doc.paragraphs])
        except Exception as e:
            logger.error(f"读取 docx/doc 失败: {e}")
    elif ext in ["xls", "xlsx"]:
        try:
            import pandas as pd
            df = pd.read_excel(file_path)
            text_content = df.to_string(index=False)
        except Exception as e:
            logger.error(f"读取 Excel 失败: {e}")
    else:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            text_content = f.read()

    # 初始化向量数据库(用作子节点检索)
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    
    # 获取或创建集合
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # 存储父文档的基础存储 (用最简单的 JSON 本地文件做 KV 存储)
    os.makedirs(STORE_DIR, exist_ok=True)
    docstore_path = os.path.join(STORE_DIR, "docstore.json")
    
    docstore = {}
    if os.path.exists(docstore_path):
        with open(docstore_path, 'r', encoding='utf-8') as f:
            docstore = json.load(f)

    # 同名上传视为更新，先移除旧的 Dense/BM25 记录。
    _remove_filename_from_indexes(filename, collection, docstore)

    # 这里会对 docs 先按照父文档切分，再在其内部做子块切分并入库
    logger.info("开始切分并生成向量（这可能需要一些时间）...")
    
    # Build parents first, then children; retrieval can return either granularity.
    parent_chunks = split_text(text_content, PARENT_CHUNK_SIZE, PARENT_CHUNK_OVERLAP)
    
    child_ids = []
    child_embeddings = []
    child_documents = []
    child_metadatas = []
    _remove_filename_from_indexes(filename, collection, docstore)
    bm25_index = _load_bm25_index()
    source_cursor = 0

    for parent_chunk in parent_chunks:
        # 使用基于内容的 MD5 哈希作为稳定的 ID
        doc_id = compute_md5(parent_chunk)
        page, section, source_cursor = _source_metadata(text_content, parent_chunk, page_ranges, source_cursor)
        
        # 存父文档进 dict
        docstore[doc_id] = parent_chunk
        
        # 切分子文档
        child_chunks = split_text(parent_chunk, CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP)
        
        valid_chunks = [ch for ch in child_chunks if ch.strip()]
        if not valid_chunks:
            continue
            
        fallback_to_local_emb = False
        if USE_ONLINE_EMBEDDING:
            try:
                from zai import ZhipuAiClient
                client = ZhipuAiClient(api_key=GLM_API_KEY)
                # 使用批处理：一次性把所有切分的子块发送给在线 API 获得 Embedding
                # 极大程度避免被在线平台的 QPS(频率限制) 直接拒绝或限流阻断
                resp = client.embeddings.create(
                    model=GLM_EMBEDDING_MODEL,
                    input=valid_chunks
                )
                for i, chunk in enumerate(valid_chunks):
                    c_id = f"{doc_id}_child_{i}"
                    child_ids.append(c_id)
                    child_embeddings.append(resp.data[i].embedding)
                    child_documents.append(chunk)
                    bm25_index["documents"][c_id] = {"doc_id": doc_id, "document_id": document_id, "parent_id": doc_id, "filename": filename, "file_type": file_type, "page": page, "section": section, "upload_time": upload_time, "document_version": document_version, "text": chunk, "tokens": tokenize_for_bm25(chunk)}
                    child_metadatas.append({"doc_id": doc_id, "document_id": document_id, "parent_id": doc_id, "filename": filename, "file_type": file_type, "page": page, "section": section, "upload_time": upload_time, "document_version": document_version})
            except Exception as e:
                logger.warning(f"⚠️ 在线 Embedding API (ingest) 调用失败: {e}，正在切换为本地 Ollama...")
                fallback_to_local_emb = True
                
        if not USE_ONLINE_EMBEDDING or fallback_to_local_emb:
            for i, chunk in enumerate(valid_chunks):
                # 调用 Ollama 原生接口获取 Embedding
                response = ollama.embeddings(
                    model=EMBEDDING_MODEL,
                    prompt=chunk
                )
                
                c_id = f"{doc_id}_child_{i}"
                child_ids.append(c_id)
                child_embeddings.append(response["embedding"])
                child_documents.append(chunk)
                bm25_index["documents"][c_id] = {"doc_id": doc_id, "document_id": document_id, "parent_id": doc_id, "filename": filename, "file_type": file_type, "page": page, "section": section, "upload_time": upload_time, "document_version": document_version, "text": chunk, "tokens": tokenize_for_bm25(chunk)}
                child_metadatas.append({"doc_id": doc_id, "document_id": document_id, "parent_id": doc_id, "filename": filename, "file_type": file_type, "page": page, "section": section, "upload_time": upload_time, "document_version": document_version})

    # 保存父文档
    with open(docstore_path, 'w', encoding='utf-8') as f:
        json.dump(docstore, f, ensure_ascii=False)

    # 存子文档（并生成向量到 Chroma）
    if child_ids:
        # --- 新增：记录写入向量数据库的内容 ---
        logger.debug("\n" + "📥"*20)
        logger.debug(f">> [输入] 即将写入向量数据库的子块，共计 {len(child_documents)} 个片段:")
        for idx, doc in enumerate(child_documents): 
            logger.debug(f"\n++++++++++【入库片段录入 {idx+1}/{len(child_documents)}】++++++++++\n{doc}\n----------------------------------")
        logger.debug("📥"*20 + "\n")
        
        # Chroma 的 add 方法如果遇到相同的 ID 会报错，使用 upsert 可实现存在即覆盖（幂等）
        batch_size = 100
        for i in range(0, len(child_ids), batch_size):
            collection.upsert(
                ids=child_ids[i:i+batch_size],
                embeddings=child_embeddings[i:i+batch_size],
                documents=child_documents[i:i+batch_size],
                metadatas=child_metadatas[i:i+batch_size]
            )
    _save_bm25_index(bm25_index)
    logger.info(f"BM25 索引已更新，当前子块数: {len(bm25_index['documents'])}")
    logger.info("入库完成！")

    registry["documents"][filename] = {
        "document_id": document_id,
        "filename": filename,
        "file_hash": file_hash,
        "document_version": document_version,
        "update_time": update_time,
        "file_type": file_type,
        "parent_ids": sorted({meta.get("doc_id") for meta in child_metadatas if meta.get("doc_id")}),
        "chunk_ids": child_ids,
    }
    _save_document_registry(registry)
    check_integrity()
    return registry["documents"][filename]

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(BASE_DIR, "data.txt")
    if os.path.exists(data_path):
        setup_ingestion_pipeline(data_path)
    else:
        logger.error(f"未找到 {data_path}")

