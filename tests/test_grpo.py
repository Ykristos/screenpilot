import pytest
import torch

from screenpilot.train.grpo import click_rewards, completion_mask, group_advantages, grpo_loss

EOS, PAD = 2, 0


def test_completion_mask_stops_after_first_eos():
    seqs = torch.tensor([
        [9, 9, 5, 6, EOS, PAD, PAD],  # finished early, padded
        [9, 9, 5, EOS, 7, 7, 7],      # junk after eos is ignored
        [9, 9, 5, 6, 7, 8, 1],        # hit max_new_tokens, no eos
    ])
    assert completion_mask(seqs, 2, EOS, PAD).tolist() == [
        [1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]


def test_advantages_are_group_relative():
    adv = group_advantages(torch.tensor([1.0, 0, 0, 0, 0, 0, 1, 1]))  # 3 of 8 hit
    assert adv[0] == pytest.approx(1.208, abs=1e-3) and adv[1] == pytest.approx(-0.725, abs=1e-3)
    assert adv.sum() == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize("r", [[1.0] * 8, [0.0] * 8])
def test_equal_rewards_give_no_signal(r):
    assert group_advantages(torch.tensor(r)) is None


def test_click_rewards_parse_map_and_score():
    texts = ['{"point_2d": [10, 10]}', '{"point_2d": [90, 90]}', "no idea"]
    r, unparsed = click_rewards(texts, lambda p: (p[0] * 2, p[1] * 2), bbox=(0, 0, 50, 50))
    assert r.tolist() == [1.0, 0.0, 0.0] and unparsed == 1


def test_loss_gradient_raises_good_and_lowers_bad_samples():
    logp = torch.zeros(2, 3, requires_grad=True)
    mask = torch.tensor([[1.0, 1, 0], [1, 1, 1]])
    per_seq, _ = grpo_loss(logp, torch.tensor([1.0, -1.0]), mask)
    per_seq.sum().backward()
    # minimizing the loss moves logp against the gradient: up for A>0, down for A<0, masked untouched
    assert (logp.grad[0, :2] < 0).all() and (logp.grad[1] > 0).all() and logp.grad[0, 2] == 0


def test_k3_kl_is_zero_at_reference_and_positive_away():
    logp = torch.tensor([[-1.0, -2.0]])
    mask = torch.ones(1, 2)
    _, kl_same = grpo_loss(logp, torch.zeros(1), mask, ref_logp=logp.clone(), beta=0.1)
    _, kl_diff = grpo_loss(logp, torch.zeros(1), mask, ref_logp=logp - 0.5, beta=0.1)
    assert torch.allclose(kl_same, torch.zeros_like(kl_same)) and (kl_diff > 0).all()
