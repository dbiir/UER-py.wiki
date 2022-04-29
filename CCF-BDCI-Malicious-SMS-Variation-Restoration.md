Here is a short summary of our solution on [CCF-BDCI-Malicious SMS Variation Restoration](https://www.datafountain.cn/competitions/508).

### BART-base
Fine-tune and do inference on [cluecorpussmall_bart_base_seq512_model.bin-1000000](https://share.weiyun.com/PIlmx3DZ):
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

### BART-large
Fine-tune and do inference on [cluecorpussmall_bart_large_seq512_model.bin-1000000](https://share.weiyun.com/RLg7twVN):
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

### PEGASUS-base
Fine-tune and do inference on [cluecorpussmall_pegasus_base_seq512_model_old.bin-1000000](https://share.weiyun.com/XwwlZFZ5):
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

### PEGASUS-large
Fine-tune and do inference on [cluecorpussmall_pegasus_large_seq512_model.bin-1000000](https://share.weiyun.com/3OlsabsQ):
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
