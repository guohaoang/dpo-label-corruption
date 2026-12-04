import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from dpolc.logprobs import Seq, collate, sequence_logprobs


def _tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


def _manual(model, s: Seq) -> float:
    ids = torch.tensor([s.prompt + s.response])
    logp = torch.log_softmax(model(input_ids=ids).logits[0].float(), -1)
    total = 0.0
    for t in range(len(s.prompt), len(s.prompt) + len(s.response)):
        total += logp[t - 1, ids[0, t]].item()
    return total


def test_batched_scores_match_unpadded_manual_sum():
    model = _tiny_model()
    seqs = [Seq([1, 2, 3], [4, 5, 6, 7]), Seq([8, 9], [10]), Seq([11, 12, 13, 14, 15], [16, 17])]
    with torch.no_grad():
        got = sequence_logprobs(model, collate(seqs, pad_id=0, device="cpu"))
    want = torch.tensor([_manual(model, s) for s in seqs])
    assert torch.allclose(got, want, atol=1e-4)


def test_prompt_tokens_are_not_scored():
    model = _tiny_model()
    a, b = Seq([1, 2, 3], [4, 5]), Seq([9, 2, 3], [4, 5])
    with torch.no_grad():
        la = sequence_logprobs(model, collate([a], 0, "cpu"))
        lb = sequence_logprobs(model, collate([b], 0, "cpu"))
    # Different prompts change the conditional, but the score covers exactly 2 tokens either way.
    assert la.shape == lb.shape == (1,)
    assert collate([a], 0, "cpu")["score_mask"].sum() == 2
