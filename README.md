# IMDB Sentiment Analysis with ULMFiT

Deep learning sentiment classifier achieving 94.08% accuracy on IMDB movie reviews using transfer learning with ULMFiT architecture.

## Project Overview

This project implements a state-of-the-art sentiment classifier using Universal Language Model Fine-tuning (ULMFiT) to analyze movie reviews from the IMDB dataset. The model outperforms traditional approaches (TF-IDF + Naive Bayes) by 10.4%.

### Key Results
- **Accuracy**: 94.08% on test set
- **Dataset**: 50,000 IMDB movie reviews (25K train, 25K test)
- **Architecture**: AWD-LSTM with two-stage transfer learning
- **Training Time**: ~3 hours total (2.5h language model + 40min classifier)

## Technical Implementation

### Architecture
- **Stage 1**: Language model fine-tuning on IMDB corpus (AWD-LSTM)
- **Stage 2**: Binary sentiment classifier training

### Technologies Used
- Python 3.11
- PyTorch
- fastai
- Google Colab (GPU: Tesla T4)

### Dataset
- Source: IMDB Large Movie Review Dataset
- Size: 50,000 reviews (balanced positive/negative)
- Split: 90% training, 10% validation

## Performance Metrics

| Metric | Value |
|--------|-------|
| Test Accuracy | 94.08% |
| Training Accuracy | 94.08% |
| Validation Loss | 0.1634 |

### Comparison with Baseline
| Method | Accuracy |
|--------|----------|
| ULMFiT (this project) | 94.08% |
| TF-IDF + Naive Bayes | 83.68% |
| **Improvement** | **+10.4%** |

## Key Findings

1. **Transfer Learning Effectiveness**: Two-stage approach significantly outperformed single-stage training
2. **Training Efficiency**: 94% accuracy achieved in ~3 hours vs. days for training from scratch
3. **Comparison**: 10.4% improvement over traditional TF-IDF approach

## Future Improvements
- Implement data augmentation techniques
- Experiment with other architectures (BERT, RoBERTa)
- Deploy as web API for real-time predictions
- Add multi-class sentiment analysis (beyond binary)

## Author
Lisa Tran
- [GitHub](https://github.com/lisatran183)
- [LinkedIn](https://www.linkedin.com/in/lisa-tran-analytics/)
