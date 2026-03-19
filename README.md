# Triple-Encoder-with-Multi-Task-Learning-MTL-for-Text-Classification

The pipeline begins with input text, which can belong to any language or domain. This text is first passed through Byte-Level BPE (Byte Pair Encoding) tokenization. Instead of treating words as whole units, BPE breaks them into smaller subword units or byte-level pieces. This is especially useful in multilingual settings because it can handle rare words, spelling variations, and different scripts efficiently. In simple terms, it converts raw text into a sequence of tokens that the model can understand, while preserving meaning even for unseen words.

Once tokenized, the same input is fed in parallel into three powerful transformer models: MuRIL, Multilingual BERT (mBERT), and XLM-RoBERTa (XLM-R). Each of these models has been trained on different datasets and linguistic distributions, so they capture different aspects of language.

MuRIL is strong in Indian languages and code-mixed text.

mBERT provides a general multilingual understanding.

XLM-R is trained on massive multilingual corpora, capturing deeper contextual relationships.

You can think of these three models as three experts, each interpreting the same sentence from a slightly different perspective.

From each model, we extract the CLS embedding, which represents the overall meaning of the input sentence. This embedding is like a compressed summary of the entire text. Since each encoder produces its own 768-dimensional CLS vector, combining three encoders gives a richer representation.

These embeddings are then concatenated, meaning they are joined together into one long vector. This step is important because it preserves information from all three models without losing any of their unique contributions. Instead of averaging or merging them blindly, concatenation keeps each model’s knowledge intact.

The combined vector is passed into a fusion network, which consists of dense (fully connected) layers, activation functions, layer normalization, and dropout. This stage acts like a refinement layer. It learns how to mix and compress the combined information into a more meaningful and compact representation.

Dense layers learn patterns across encoders

Layer normalization stabilizes training

Dropout prevents overfitting

After fusion, the model produces a shared representation that captures both general and task-relevant features.

Next comes the task-specific heads. Since this is a multi-task learning (MTL) setup, the model handles multiple tasks (e.g., sentiment analysis, offensive detection) simultaneously. Each task has its own output layer (a linear classifier). The shared fused representation is passed to the appropriate head depending on the task.

Finally, the model outputs predictions for each task. These predictions are optimized using task-specific loss functions, often with weighting to balance different tasks. Over time, the model learns both shared knowledge (common across tasks) and specialized knowledge (unique to each task).

In summary, this architecture works like a team of expert models whose knowledge is combined, refined, and then applied to multiple tasks, making it powerful for multilingual and multi-task NLP problems.
