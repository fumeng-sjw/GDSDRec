# GDSDRec

This is our Pytorch implementation for the paper: "**Graph-Enhanced Discrete Intent and Spectral Aware Guided Diffusion Model for Sequential  Recommendation **".

## Environment  Requirement

* Pytorch>=1.11.0
* Python>=3.7  

## Usage

Please run the following command to install all the requirements:  

```python
pip install -r requirements.txt
```


## Train Model

Please train the model using the Python script `main.py`.

You can run the following command to train the model on Beauty datasets:

```
python main.py --data_name Beauty --rec_weight 1. --alpha 0.1 --beta 0.1 --f_neg --intent_num 1024 --hidden_dropout_prob 0.5 --attention_probs_dropout_prob 0.5 --p 13
```
## Acknowledgment

- Transformer and training pipeline are implemented based on [ICSRec](https://github.com/qinhsiu/icsrec) and [BSARec](https://github.com/yehjin-shin/BSARec). Thanks them for providing efficient implementation.





