from pathlib import Path
import pandas as pd
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    PyPDFLoader,
    UnstructuredExcelLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf_documents(
    file_path: str,
    engine: str = "pypdf",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[Document]:
    """读取 PDF 并按需切分为 Document 列表。engine 支持 'pypdf' 或 'pymupdf'。"""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF 文件不存在：{file_path}")

    if engine == "pypdf":
        loader = PyPDFLoader(str(path))
    elif engine == "pymupdf":
        loader = PyMuPDFLoader(str(path))
    else:
        raise ValueError(f"不支持的 PDF 引擎：{engine}，可选 'pypdf' 或 'pymupdf'")

    pages = loader.load()
    print(f"[PDF:{engine}] 共加载 {len(pages)} 页")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(pages)
    print(f"[PDF:{engine}] 切分为 {len(chunks)} 个文本块")
    return chunks


def load_excel_documents(
    file_path: str,
    mode: str = "markdown",
) -> list[Document]:
    """
    读取 Excel 文件并转换为 Document 列表。
    mode 支持：
    - 'markdown'：使用 pandas 将每个工作表转为 Markdown 表格（轻量、对 LLM 友好）
    - 'elements'：使用 UnstructuredExcelLoader 按元素拆分并保留 text_as_html 元数据
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Excel 文件不存在：{file_path}")

    if mode == "markdown":
        sheets: dict[str, pd.DataFrame] = pd.read_excel(str(path), sheet_name=None)
        documents: list[Document] = []

        for sheet_name, df in sheets.items():
            cleaned_df = df.dropna(how="all").dropna(axis=1, how="all")
            markdown_table = cleaned_df.to_markdown(index=False)
            documents.append(
                Document(
                    page_content=f"工作表名称：{sheet_name}\n\n{markdown_table}",
                    metadata={
                        "source": str(path),
                        "sheet_name": sheet_name,
                        "row_count": len(cleaned_df),
                    },
                )
            )
        print(f"[Excel:markdown] 共生成 {len(documents)} 个工作表文档")
        return documents

    if mode == "elements":
        loader = UnstructuredExcelLoader(str(path), mode="elements")
        docs = loader.load()
        print(f"[Excel:elements] 共解析 {len(docs)} 个元素")
        return docs

    raise ValueError(f"不支持的 Excel 模式：{mode}，可选 'markdown' 或 'elements'")


def main():
    pdf_path = "sample.pdf"
    excel_path = "sales_data.xlsx"

    # 1. 测试读取 PDF（若本地存在则执行）
    if Path(pdf_path).exists():
        pdf_chunks = load_pdf_documents(pdf_path, engine="pypdf")
        if pdf_chunks:
            print("PDF 首块预览：", pdf_chunks[0].page_content[:120].replace("\n", " "))
            print("PDF 首块元数据：", pdf_chunks[0].metadata)
    else:
        print(f"跳过 PDF 示例：未找到 {pdf_path}")

    print("-" * 50)

    # 2. 测试读取 Excel（若本地存在则执行）
    if Path(excel_path).exists():
        excel_docs = load_excel_documents(excel_path, mode="markdown")
        if excel_docs:
            print("Excel 首表预览：\n", excel_docs[0].page_content[:200])
            print("Excel 首表元数据：", excel_docs[0].metadata)
    else:
        print(f"跳过 Excel 示例：未找到 {excel_path}")


if __name__ == "__main__":
    main()