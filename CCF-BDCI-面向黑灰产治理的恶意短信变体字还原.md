以下是[CCF-BDCI-恶意短信变体字还原](https://www.datafountain.cn/competitions/508)解决方案的简要介绍。

### 使用BART-base模型
利用[cluecorpussmall_bart_base_seq512_model.bin-1000000](https://share.weiyun.com/PIlmx3DZ)在恶意短信变体字还原数据集上做微调和预测示例：
```
CUDA_VISIBLE_DEVICES=0,1 python3 finetune/run_text2text.py --pretrained_model_path models/cluecorpussmall_bart_base_seq512_model.bin-1000000 \
                                                           --vocab_path models/google_zh_vocab.txt \
                                                           --config_path models/bart/base_config.json \
                                                           --output_model_path models/duanxin_bart_base.bin \
                                                           --train_path datasets/duanxinfuyuan/train.tsv \
                                                           --dev_path datasets/duanxinfuyuan/dev.tsv \
                                                           --seq_length 192 --tgt_seq_length 192 --learning_rate 5e-5 --batch_size 16 --epochs_num 3

CUDA_VISIBLE_DEVICES=0 python3 inference/run_text2text_infer.py --load_model_path models/duanxin_bart_base.bin \
                                                                --vocab_path models/google_zh_vocab.txt \
                                                                --config_path models/bart/base_config.json \
                                                                --test_path datasets/duanxinfuyuan/test.tsv \
                                                                --prediction_path datasets/duanxinfuyuan/prediction.tsv \
                                                                --seq_length 168 --tgt_seq_length 168 --batch_size 384
```

### 使用BART-large模型
利用[cluecorpussmall_bart_large_seq512_model.bin-1000000](https://share.weiyun.com/RLg7twVN)在恶意短信变体字还原数据集上做微调和预测示例：
```
CUDA_VISIBLE_DEVICES=0,1 python3 finetune/run_text2text.py --pretrained_model_path models/cluecorpussmall_bart_large_seq512_model.bin-1000000 \
                                                           --vocab_path models/google_zh_vocab.txt \
                                                           --config_path models/bart/large_config.json \
                                                           --output_model_path models/duanxin_bart_large.bin \
                                                           --train_path datasets/duanxinfuyuan/train.tsv \
                                                           --dev_path datasets/duanxinfuyuan/dev.tsv \
                                                           --seq_length 192 --tgt_seq_length 192 --learning_rate 5e-5 --batch_size 16 --epochs_num 3

CUDA_VISIBLE_DEVICES=0 python3 inference/run_text2text_infer.py --load_model_path models/duanxin_bart_large.bin \
                                                                --vocab_path models/google_zh_vocab.txt \
                                                                --config_path models/bart/large_config.json \
                                                                --test_path datasets/duanxinfuyuan/test.tsv \
                                                                --prediction_path datasets/duanxinfuyuan/prediction.tsv \
                                                                --seq_length 168 --tgt_seq_length 168 --batch_size 384
```

### 使用PEGASUS-base模型
利用[cluecorpussmall_pegasus_base_seq512_model_old.bin-1000000](https://share.weiyun.com/XwwlZFZ5)在恶意短信变体字还原数据集上做微调和预测示例：
```
CUDA_VISIBLE_DEVICES=0,1 python3 finetune/run_text2text.py --pretrained_model_path models/cluecorpussmall_pegasus_base_seq512_model_old.bin-1000000 \
                                                           --vocab_path models/google_zh_vocab.txt \
                                                           --config_path models/pegasus/base_config.json \
                                                           --output_model_path models/duanxin_pegasus_base.bin \
                                                           --train_path datasets/duanxinfuyuan/train.tsv \
                                                           --dev_path datasets/duanxinfuyuan/dev.tsv \
                                                           --seq_length 192 --tgt_seq_length 192 --learning_rate 5e-5 --batch_size 16 --epochs_num 3

CUDA_VISIBLE_DEVICES=0 python3 inference/run_text2text_infer.py --load_model_path models/duanxin_pegasus_base.bin \
                                                                --vocab_path models/google_zh_vocab.txt \
                                                                --config_path models/pegasus/base_config.json \
                                                                --test_path datasets/duanxinfuyuan/test.tsv \
                                                                --prediction_path datasets/duanxinfuyuan/prediction.tsv \
                                                                --seq_length 168 --tgt_seq_length 168 --batch_size 384
```

### 使用PEGASUS-large模型
利用[cluecorpussmall_pegasus_large_seq512_model.bin-1000000](https://share.weiyun.com/3OlsabsQ)在恶意短信变体字还原数据集上做微调和预测示例：
```
CUDA_VISIBLE_DEVICES=0,1 python3 finetune/run_text2text.py --pretrained_model_path models/cluecorpussmall_pegasus_large_seq512_model.bin-1000000 \
                                                           --vocab_path models/google_zh_vocab.txt \
                                                           --config_path models/pegasus/large_config.json \
                                                           --output_model_path models/duanxin_pegasus_large.bin \
                                                           --train_path datasets/duanxinfuyuan/train.tsv \
                                                           --dev_path datasets/duanxinfuyuan/dev.tsv \
                                                           --seq_length 192 --tgt_seq_length 192 --learning_rate 5e-5 --batch_size 16 --epochs_num 3

CUDA_VISIBLE_DEVICES=0 python3 inference/run_text2text_infer.py --load_model_path models/duanxin_pegasus_large.bin \
                                                                --vocab_path models/google_zh_vocab.txt \
                                                                --config_path models/pegasus/large_config.json \
                                                                --test_path datasets/duanxinfuyuan/test.tsv \
                                                                --prediction_path datasets/duanxinfuyuan/prediction.tsv \
                                                                --seq_length 168 --tgt_seq_length 168 --batch_size 384
```
