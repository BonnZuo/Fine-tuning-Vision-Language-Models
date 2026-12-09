import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from chartqa.training.common import encode_training, messages, target_text


class FakeProcessor:
    image_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        prefix = [10, 99, 11, 12]
        ids = prefix if len(messages) == 1 else prefix + [20, 21, 0]
        return {'input_ids': torch.tensor([ids]), 'attention_mask': torch.tensor([[1] * (len(ids) - 1) + [0]]) if len(messages) > 1 else torch.tensor([[1] * len(ids)])}


def sample():
    return {'id': 'sample', 'question': 'What?', 'answers': ['42'], 'width': 100, 'height': 100, 'evidence': [{'role': 'value', 'bbox_xyxy': [10, 20, 30, 40]}]}


def test_loss_mask_excludes_prompt_image_and_padding():
    batch, prefix = encode_training(FakeProcessor(), None, sample(), 'joint')
    assert prefix == 4
    assert batch['labels'].tolist() == [[-100, -100, -100, -100, 20, 21, -100]]


def test_target_for_answer_joint_missing_and_confirmed_empty():
    s = sample()
    assert json.loads(target_text(s, 'answer')) == {'answer': '42'}
    assert json.loads(target_text(s, 'joint'))['evidence'] == [{'role': 'value', 'bbox_1000': [100, 200, 300, 400]}]
    assert json.loads(target_text({**s, 'evidence': None}, 'joint')) == {'answer': '42'}
    assert json.loads(target_text({**s, 'evidence': []}, 'joint'))['evidence'] == []


def test_prompt_does_not_include_labels():
    s = sample()
    prompt = str(messages('image', s['question'], 'joint'))
    assert '42' not in prompt
    assert '[10, 20, 30, 40]' not in prompt
