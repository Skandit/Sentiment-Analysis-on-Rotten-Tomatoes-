from tokenizers import Tokenizer, models, trainers
from tokenizers import normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast


def build_bpe_tokenizer(texts, vocab_size=8000, max_length=128):
    special_tokens = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"
    ]

    tok = Tokenizer(models.BPE(unk_token="[UNK]"))

    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens
    )

    tok.train_from_iterator(texts, trainer=trainer)

    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[
            ("[CLS]", tok.token_to_id("[CLS]")),
            ("[SEP]", tok.token_to_id("[SEP]"))
        ]
    )

    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=max_length
    )
