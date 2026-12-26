# CS224N — Natural Language Processing with Deep Learning

- [Stanford · Winter 2026](https://web.stanford.edu/class/cs224n/)

## [Word Vectors](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture02-wordvecs.pdf)

- **WordNet** groups synonyms into sets and links them to broader concepts called hypernyms. For example, *vehicle* is a hypernym of *car*.
- **Distributional semantics** uses the words that frequently appear near a word to infer its meaning.
- **Word vectors** (also called embeddings or neural word representations) encode words as dense vectors. Words with similar contexts tend to have high cosine similarity.
- **Word2vec** learns two vectors per word, one for each role in a prediction.
  - **Skip-gram** predicts surrounding words from the center word. **CBOW** predicts the center word from surrounding words.
  - **Softmax** converts dot products between the center vector and all context vectors into probabilities.
  - **Training** minimizes the average negative log probability of observed context words.
  - **Gradient** for the center vector equals the model’s probability-weighted average context vector minus the observed context vector.
  - **Stochastic gradient descent** updates vectors using sampled windows. Subtracting the gradient moves the center vector toward the observed context and away from the model’s average prediction.
  - **Negative sampling** trains a binary classifier to distinguish observed pairs from randomly sampled pairs, avoiding a full vocabulary sum.
- **Count-based methods** record how often words appear together in a co-occurrence matrix.
  - **Truncated SVD** compresses the matrix into fewer dimensions. Scaling counts first reduces the influence of very frequent words.
  - **GloVe** learns vectors whose dot products plus bias terms approximate the logarithm of co-occurrence counts.
- **Evaluation**
  - **Intrinsic tests** measure word similarity or solve analogies using vector arithmetic, such as *Paris − France + Italy ≈ Rome*.
  - **Extrinsic tests** measure how much the embeddings help a downstream task such as named entity recognition.

## [Neural Network Foundations](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture03-neuralnets.pdf)

- **Named entity recognition** labels tokens as people, locations, organizations, or other categories. A window classifier concatenates neighboring embeddings into one input vector $x$. In *museums in Paris are amazing*, the surrounding words help identify *Paris* as a location.
- **Hidden layers** learn features from the input. A layer computes $z = Wx + b$ and applies a nonlinear activation such as ReLU or tanh to get $h = f(z)$. Without nonlinearities, stacked affine layers collapse into a single affine transformation.
- **Classification** uses softmax to turn class scores into probabilities. For a gold label $y$, the cross-entropy loss is $L = -\log p(y \mid x)$. Gradient descent can update both the classifier weights and the word embeddings.
- **Jacobians** collect the partial derivatives of each output with respect to each input. An elementwise activation has a diagonal Jacobian because each output depends only on its corresponding input.
- **Backpropagation** applies the chain rule across a computation graph.
  - The **forward pass** computes the loss and saves intermediate values.
  - The **backward pass** combines the incoming gradient with each operation’s local derivative. When a value feeds multiple branches, their gradient contributions add.
  - For $z = Wx + b$ with column vectors and $\delta = \nabla_z L$, the gradients are $\nabla_W L = \delta x^\top$, $\nabla_b L = \delta$, and $\nabla_x L = W^\top \delta$. Each gradient has the same shape as its parameter or input.
- **Gradient checking** compares a backpropagated derivative with a numerical estimate obtained by perturbing one parameter slightly in both directions.

## [Language Models and Recurrent Neural Networks](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture04-rnnlm.pdf)

- **Language models** predict the next token given the preceding tokens. The chain rule gives the probability of a sequence as $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$.
  - **N-gram models** estimate probabilities from counts using the previous $n-1$ tokens. Longer contexts occur less often. **Smoothing** reserves probability for unseen sequences, while **backoff** uses shorter contexts when counts are missing.
  - **Fixed-window neural models** generalize across similar contexts using embeddings. Widening the window increases the number of weights.
- **Recurrent neural networks (RNNs)** reuse the same weights at every step. The hidden state $h_t = \tanh(W_h h_{t-1} + W_x e_t + b)$ combines the previous state with the current embedding $e_t$. A softmax layer predicts the next token from $h_t$.
  - **Generation** samples a token from the predicted distribution and feeds it back into the model.
  - **Backpropagation through time** unfolds the recurrence and sums gradient contributions to shared weights across time steps.
  - **Perplexity** equals $e^L$ for mean next-token loss $L$ measured in natural log units. Lower values indicate better predictions on the same test data with the same tokenization.
- **Vanishing and exploding gradients** arise when repeated multiplication by Jacobians shrinks or amplifies gradients over time.
  - Vanishing gradients make distant dependencies hard to learn. **LSTMs** use gates to control what information persists in memory.
  - **Gradient clipping** rescales gradients whose norm exceeds a threshold, limiting the size of an update.
- **Sequence-to-sequence translation** uses an encoder RNN to summarize the source sentence. Its final state initializes a decoder RNN that generates the translation one token at a time until it predicts an end token.

## [Attention and Transformers](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf)

- **Attention in translation** lets the decoder revisit all encoder states at each step. It computes a weighted average of these states, so different source words can guide each prediction.
- **Self-attention** derives queries, keys, and values from the same sequence. Each token’s query scores other tokens’ keys to determine how much their values contribute to its output.
  - **Scaled dot-product attention** computes $\mathrm{softmax}(QK^\top / \sqrt{d_k})V$. Dividing by the square root of the key dimension keeps large dot products from saturating the row-wise softmax.
  - **Multi-head attention** learns separate projections for each head, concatenates their outputs, and projects the result back to the model dimension.
  - **Positional encodings** give the model information about token order.
- **Transformer layers** combine attention with a feed-forward network applied independently at each position. Residual connections and layer normalization help train deep stacks.
  - **Causal masking** blocks future positions so the decoder can train on all positions in parallel without seeing the answers.
  - **Cross-attention** uses decoder queries with encoder keys and values.
- **Computational cost** grows quadratically with sequence length because full self-attention scores every pair of positions.

## [Pretraining](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture07-pretraining.pdf)

- **Pretraining** uses prediction tasks derived from raw text to train an entire model. The model learns contextual representations, so *bank* can have different vectors in *river bank* and *bank account*.
- **Subword tokenization** lets a model represent unfamiliar words with familiar pieces. **Byte-pair encoding (BPE)** builds a vocabulary by repeatedly merging the most frequent adjacent pair of symbols.
- **Pretraining objectives** determine which parts of the text the model can use to make a prediction.
  - **Encoders (BERT)** predict masked tokens using context on both sides.
  - **Decoders (GPT)** predict each token from the preceding tokens. Repeating this prediction generates text.
  - **Encoder-decoder models (T5)** replace spans of text with distinct markers. The decoder generates the missing spans in order, using the markers to identify them.
- **Fine-tuning** updates pretrained weights on task-specific examples.
- **In-context learning** lets a model infer a task from examples in the prompt while keeping its weights fixed.

## [Post-training](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture08-posttraining.pdf)

- **Instruction fine-tuning** trains a pretrained model on instructions paired with example responses. The model learns to follow instructions by predicting each response token given the prompt and preceding tokens.
- **Reinforcement learning from human feedback (RLHF)** uses comparisons between responses to the same prompt.
  - **Reward modeling** fits a scoring function to human rankings. The Bradley–Terry model estimates the probability that a reviewer prefers response $A$ over $B$ as $\sigma(r_A - r_B)$, where $\sigma$ is the sigmoid function.
  - **Policy optimization** trains the language model to generate responses with higher predicted rewards. A KL penalty discourages drift from a fixed reference model.
  - **Proximal Policy Optimization (PPO)** clips the probability ratio between the updated and previous policies in its objective to discourage large updates.
- **Direct Preference Optimization (DPO)** trains directly on response pairs without fitting a separate reward model. It increases the log odds of the preferred response over the rejected one relative to the reference model.
- **Reward hacking** occurs when a model exploits flaws in the scoring function. For example, if reviewers tend to favor longer answers, the model may learn to add detail that does little to improve accuracy.

## [Efficient Adaptation](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture09-peft.pdf)

- **Prompting** guides a frozen model with instructions or examples. In few-shot prompting, even the order of examples can change the prediction.
- **Parameter-efficient fine-tuning (PEFT)** keeps most or all pretrained weights fixed. Multiple tasks can share one base model and store only their task-specific parameters.
  - **Subnetwork selection** uses a binary mask to choose which weights remain active. **Diff pruning** instead makes the task-specific weight updates sparse.
  - **Low-rank adaptation (LoRA)** represents an update to a frozen matrix $W$ as $\Delta W = BA$. For an $m \times n$ matrix, rank $r$ requires $r(m+n)$ trainable parameters. A $1024 \times 1024$ matrix with $r=8$ needs only 16,384 trainable parameters. The update can be merged into $W$ for inference.
  - **Prompt tuning** learns continuous embeddings prepended to the input. **Prefix tuning** supplies learned keys and values to attention at each layer.
  - **Adapters** insert small trainable modules into Transformer layers. Each module projects the hidden state down to a smaller dimension, applies a nonlinearity, and projects back up before adding the result to the original state.

## [RAG and Language Agents](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf)

- **Retrieval-augmented generation (RAG)** retrieves passages from an external collection and gives them to a language model as context for answering a question.
  - **Lexical retrieval** ranks passages by matching query terms. **Dense passage retrieval (DPR)** compares learned question and passage vectors, so it can find relevant passages even when the wording differs.
  - Retrieving more passages increases the chance of finding evidence, but irrelevant passages can distract the model. Retrieval accuracy and answer accuracy can therefore diverge.
- **Language agents** use a model to choose actions, observe their results, and revise a plan. For example, an agent comparing prices can search two stores, check shipping fees, and call a calculator to compare totals.
  - **ReAct** interleaves reasoning with actions and observations. **Reflexion** stores lessons from feedback to guide later attempts.
  - **Memory** can store past experiences (episodic), facts (semantic), or reusable skills (procedural).
  - **Tool use** requires choosing a tool, supplying valid arguments, and interpreting the result.
- **Agent evaluation** can check whether the environment reached the intended state. Open-ended tasks may also need human judgment because several action sequences can succeed.

## [Evaluation](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture11-evaluation.pdf)

- **Benchmark design** starts with the capability a test should measure. MMLU covers many subjects, while HANS tests whether models rely on shortcuts in natural language inference.
  - **Spurious correlations** let models score well for the wrong reason. For example, *the dog chased the cat* and *the cat chased the dog* share every word, yet neither sentence implies the other.
- **Automatic metrics** depend on the range of valid answers.
  - **Exact match** works for fixed answer choices. For free-form text, word overlap can penalize valid paraphrases. **BERTScore** compares contextual token embeddings to capture semantic similarity.
  - **Vendi Score** measures diversity within a set of outputs. **MAUVE** compares the distributions of generated and human-written text.
- **Preference evaluation** asks judges to compare responses. Chatbot Arena collects human votes on anonymous model outputs. **LLM judges** can apply a rubric at scale, but their judgments can depend on response order.
- **Data contamination** occurs when training data includes test examples, making memorization hard to distinguish from generalization.
- **Goodhart’s law** explains why optimizing a benchmark score can weaken its usefulness as a measure of the underlying skill.
