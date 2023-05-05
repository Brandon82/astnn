# ASTNN - An Equivalent Mutant Identifier
Neural networks that predict whether a mutant of a Java method is equivalent to the original program. This project is a fork of [ASTNN](https://github.com/zhangj111/astnn), an **Abstract Syntax Tree Neural Network** for source code classification and clone detection. The fork uses ASTNN for a new task and adds a second model that is based on **Code2Vec**.

## What is an equivalent mutant?
Mutation testing measures how good a test suite is. A tool makes many copies of a program, each with one small change, such as `<` to `<=`. These copies are called mutants. If a test fails on a mutant, the test suite found the change.

Some changes have no effect on what the program does, so no test can ever find them:

```java
for (int i = 0; i < 10; i++) { sum += i; }   // original
for (int i = 0; i != 10; i++) { sum += i; }  // equivalent mutant
```

Equivalent mutants make the results of mutation testing less accurate, and it takes a lot of time to find them by hand. The models in this project learn to find them from the code of the mutated method alone.

## Main difference from the original: Code2Vec
The original ASTNN learns how to represent code as part of its own training. The second model in this fork gets its code vectors from [Code2Vec](https://github.com/tech-srl/code2vec) instead, a separate neural network that represents a method by the paths between the names and values in its AST.

| | ASTNN model | Code2Vec model |
|---|---|---|
| **Files** | `model.py`, `train.py` | `model_c2v.py`, `train_c2v.py` |
| **Input** | Small trees from the AST | Code vectors that Code2Vec made before the training |
| **Encoder** | Tree encoder that starts from Word2Vec vectors | One linear layer |
| **Classifier** | Bidirectional GRU, max pooling and a linear layer | The same |
| **How it learns code** | During the training, for this task only | Before the training, on a different task: to predict the names of methods |
| **What it keeps** | The structure of each statement and the order of the statements | A weighted mix of paths through the AST, mostly without their order |
| **Advantages** | Adapts to the small changes that make a mutant. Does not need a second network. | Can use knowledge from much more code than this dataset has. Trains faster, with a simpler encoder. |
| **Disadvantages** | Learns only from a small dataset with few equivalent mutants, so it can overfit. Trains more slowly, because it must go through each tree. | The vectors do not adapt to this task. A mutant can get almost the same vector as its original, and variable names have a large effect. |

The last four rows describe what to expect in theory, not measured results. Only the input and the encoder change, so the two ways to represent code can be compared on the same task.

## How it works
1. **Build the mutants** (`parser/`): The [MutantBench dataset](https://b2share.eudat.eu/records/fd8e674385214fe9a327941525c31f53) stores each mutant only as a diff. The parser applies each diff to its original program and extracts the changed method. The result is 3,076 Java methods, of which 477 are equivalent mutants.
2. **Prepare the data** (`pipeline.py`): Each method is parsed into an AST, and the data is split into training, validation and test sets (3:1:1). For the ASTNN model, each AST is cut into small trees, about one for each statement, and Word2Vec learns vectors for the node types and names.
3. **Train** (`train.py` or `train_c2v.py`): The encoder turns the input into vectors, the GRU reads them in order, and the last layer predicts equivalent or not equivalent. The scripts save the model and its accuracy, precision, recall and F1 score.
4. **Predict** (`test_from_trained.py`): Loads a trained ASTNN model and predicts the label of a method.

`open_data.py` converts the `.pkl` files of these steps to `.csv`, so that they are easier to read.

> The prepared data, the Code2Vec vectors and the trained models are not in this repository. The parsed mutants are in `parser/parser_results/myprograms.csv`.

## Conclusion
Both models were trained on the mutants in `parser/parser_results/myprograms.csv`. For this task, the Code2Vec model is expected to be less accurate than the ASTNN model. A mutant differs from its original by one small change, and Code2Vec was made to describe what a method does as a whole, so its vectors can hide that change. ASTNN learns from each statement which changes matter, so it is the better fit to find equivalent mutants.

## Requirements
The original ASTNN used Python 3.6 and older libraries. This fork is updated to:

```
python 3.10
pandas 2.0.0
gensim 4.3.1
scikit-learn 1.2.2
torch 2.0.0
pycparser 2.21
javalang 0.13
```

The parser has its own [README](parser/README.md) and also needs `rdflib` 6.3.2.
