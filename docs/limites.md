## Table Extraction Limitation

Tables in research papers are extracted line by line instead of preserving their original structure. This can lead to a loss of relationships between rows and columns, making it difficult for the RAG system to correctly understand and retrieve information from tables.

## Figure and Image Extraction Limitation

Images, diagrams, and charts are not properly extracted or interpreted during document processing. As a result, important information contained in these visual elements may be lost.

## Reference and Citation Limitation

References and citations are separated from the paragraphs they support during chunking. This can make it difficult to identify the original source of certain information.

## Irrelevant Content in Chunks

During document processing, some chunks may contain content that is not directly relevant to the main research topic, such as experimental descriptions or examples from other tasks. This may introduce unnecessary information into the retrieval process and affect the relevance of the retrieved results.