# Sequence Modeling Examples

This experiment compares two activation functions and two preprocessing
conditions using a lightweight NumPy classifier over Word2Vec context
embeddings.

Best configuration: `include_stopwords=True`, `activation=relu`

```text
Experiment: include_stopwords=True, activation=tanh
Train sequences: 12000
Test sequences: 3000
Cross-entropy loss: 4.5546
Top-1 accuracy: 0.1343
Top-5 accuracy: 0.3093
Longest-doc context: long, story, short
Predicted last two words: to, the
Actual last two words: last, night

Experiment: include_stopwords=True, activation=relu
Train sequences: 12000
Test sequences: 3000
Cross-entropy loss: 4.5736
Top-1 accuracy: 0.1377
Top-5 accuracy: 0.3183
Longest-doc context: long, story, short
Predicted last two words: the, the
Actual last two words: last, night

Experiment: include_stopwords=False, activation=tanh
Train sequences: 12000
Test sequences: 3000
Cross-entropy loss: 5.2090
Top-1 accuracy: 0.0307
Top-5 accuracy: 0.1137
Longest-doc context: long, story, short
Predicted last two words: tuesday, tuesday
Actual last two words: last, night

Experiment: include_stopwords=False, activation=relu
Train sequences: 12000
Test sequences: 3000
Cross-entropy loss: 5.1840
Top-1 accuracy: 0.0310
Top-5 accuracy: 0.1263
Longest-doc context: long, story, short
Predicted last two words: tuesday, tuesday
Actual last two words: last, night
```
