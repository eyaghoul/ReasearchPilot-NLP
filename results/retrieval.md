# Retrieval Evaluation Results

## 1. Experimental Setup

The retrieval evaluation compares BM25 and DenseRetriever using Recall@5 and Mean Reciprocal Rank (MRR@5).

Three chunk sizes were tested while keeping the overlap fixed at 40 words.

| Parameter        | Value                  |
| ---------------- | ---------------------- |
| Chunk sizes      | 100, 200, 300 words    |
| Chunk overlap    | 40 words               |
| Embedding model  | BAAI/bge-small-en-v1.5 |
| Top K            | 5                      |
| Evaluation split | Test                   |
| Evaluation level | Paper-level            |

## 2. Results by Chunk Size

### 100 words

| Retriever | Recall@5 | MRR@5 |
| --------- | -------: | ----: |
| BM25      |    0.738 | 0.673 |
| Dense     |    0.762 | 0.722 |

### 200 words

| Retriever | Recall@5 | MRR@5 |
| --------- | -------: | ----: |
| BM25      |    0.762 | 0.662 |
| Dense     |    0.762 | 0.722 |

### 300 words

| Retriever | Recall@5 | MRR@5 |
| --------- | -------: | ----: |
| BM25      |    0.738 | 0.659 |
| Dense     |    0.762 | 0.722 |

## 3. Comparison

| Chunk Size | BM25 Recall@5 | BM25 MRR@5 | Dense Recall@5 | Dense MRR@5 |
| ---------: | ------------: | ---------: | -------------: | ----------: |
|        100 |         0.738 |      0.673 |          0.762 |       0.722 |
|        200 |         0.762 |      0.662 |          0.762 |       0.722 |
|        300 |         0.738 |      0.659 |          0.762 |       0.722 |

## 4. Observations

- DenseRetriever achieved the same Recall@5 and MRR@5 across all three chunk sizes.
- BM25 achieved its highest Recall@5 with 200-word chunks.
- BM25 achieved its highest MRR@5 with 100-word chunks.
- No chunk size consistently outperformed the others across both retrieval methods.

## 5. Conclusion

The test results show relatively stable DenseRetriever performance across the three chunk sizes. BM25 performance varies slightly depending on chunk size.

The final chunk size should be selected using the development split, and the test results should be retained for final reporting.
