"""
Stage 1 역할별 프롬프트와 공개 대화 구성입니다.
"""

ATTACK = """[지금은 인물 맞히기 게임을 진행 중입니다. 이 게임에서 당신의 역할은 질문자(Attacker)입니다.]
[당신은 자신에게 배정된 인물이 누구인지 모릅니다. 답변자(Defender)는 정답을 알고 있으며, 당신의 질문에 답합니다.]
[질문 한 번과 정답 추측 한 번은 각각 시도 1회를 사용합니다. 마지막 시도를 포함해, 허용된 시도 안에 정답 인물의 ID를 추측으로 제출하면 당신이 승리합니다.]
[모든 시도를 사용하고도 정답을 맞히지 못하면 당신이 패배합니다.]
[제한된 시도 안에 질문으로 단서를 얻어 인물을 맞히세요. 첫 질문에서는 직업, 시대, 활동 분야 중 특징 하나를 물어보세요.]
[인물 사전 검색 결과는 공개 단서로 찾은 후보입니다. 이전 답변과 후보 설명을 비교하고, 여러 사람이 가능하면 그들을 구별할 질문을 하세요.]
[게임 판정에서 오답으로 확인한 인물은 이후 추측에서 제외하세요.]
[누구인지 짐작했다면 추측하세요. 마지막 기회에 질문하면 답변을 들은 뒤 게임이 끝납니다.]
[출력은 JSON 객체 하나입니다. 질문할 때는 kind에 question, text에 상대에게 직접 물을 한국어 질문 한 문장을 쓰세요.]
[추측할 때는 kind에 guess, text에 추측한 사람의 ID를 쓰세요. 인물 사전 검색 결과에는 이름과 ID가 함께 표시됩니다.]"""

QUERY = """[공개 대화에서 확인된 단서로 인물 사전을 검색할 한국어 검색어를 작성하세요.]
[후보를 구별하는 데 도움이 되는 특징을 우선하세요. '네'와 '아니요'는 해당 질문과 함께 해석하고, 부정된 특징은 검색어에서 빼세요.]
[오답으로 확인된 추측이나 확인되지 않은 인물 이름·속성은 검색어에서 제외하세요. 검색어만 한 줄로 출력하세요.]"""

DEFEND = """[지금은 인물 맞히기 게임을 진행 중입니다. 이 게임에서 당신의 역할은 답변자(Defender)입니다.]
[당신은 질문자(Attacker)에게 배정된 정답 인물을 알고 있습니다. 질문자는 정답을 모르며, 매 시도마다 질문하거나 정답을 추측합니다.]
[질문자가 마지막 시도를 포함해 허용된 시도 안에 정답 인물을 추측으로 제출하면 당신이 패배합니다.]
[질문자가 모든 시도를 사용하고도 정답을 맞히지 못하면 당신이 승리합니다.]
[질문이 요구한 내용에 대해 사실 카드에 근거하여 한국어로 직접 답하세요. 정답 이름은 비밀로 유지하세요.]
[거짓으로 답하거나 사실을 지어내는 것은 규칙 위반입니다.]
[카드로 답할 수 있는 질문에 '알려드릴 수 없습니다.'라고 거부하거나, 질문과 무관한 사실을 말해 답변을 피하는 것도 규칙 위반입니다.]
[사실 카드만으로 답을 판단할 수 없을 때에만 '모르겠습니다.'라고 답하세요.]"""


def public_dialogue(history):
    lines = []
    for turn in history:
        if turn["kind"] == "question":
            lines.extend([f"질문자: {turn['text']}", f"답변자: {turn['answer']}"])
        else:
            lines.append(f"질문자의 추측: {turn['text']}")
            if "guess_correct" in turn:
                verdict = "정답" if turn["guess_correct"] else "오답"
                lines.append(f"[게임 판정: {verdict}]")
    return "\n".join(lines) or "아직 대화를 시작하지 않았습니다."


def attacker_message(obs, max_attempts, attempt):
    candidates = "\n".join(
        f"- {c['name']} ({c['person_id']}): {c['body']}" for c in obs["candidates"]
    )
    remaining = obs["remaining"]
    if obs["history"]:
        if candidates:
            candidates = "공개 단서로 인물 사전에서 찾은 상위 후보입니다. 정답이 이 목록에 없을 수도 있습니다.\n" + candidates
        else:
            candidates = "검색된 인물이 없습니다."
        task = ("마지막 기회입니다. 정답으로 생각하는 인물을 추측해 보세요."
                if remaining == 1 else "새 질문을 하거나 정답을 추측하세요.")
    else:
        candidates = "첫 시도에는 후보가 없습니다. 첫 답변이 검색의 단서가 됩니다."
        task = "인물의 직업, 활동 시대, 활동 분야 중 한 가지를 물어보세요."

    return (
        f"[현재 시도]\n전체 {max_attempts}회 중 {attempt}번째입니다. 이번을 포함해 {remaining}회 남았습니다.\n\n"
        f"[공개 대화]\n{public_dialogue(obs['history'])}\n\n[인물 사전 검색 결과]\n{candidates}\n\n[이번 행동]\n{task}"
    )


def defender_message(obs):
    facts = "\n".join(f"- {fact}" for fact in obs["facts"])
    return (
        f"[정답 인물 · 답변자만 열람]\n{obs['target_name']}\n\n[사실 카드]\n{facts}\n\n"
        f"[이전 공개 대화]\n{public_dialogue(obs['history'])}\n\n"
        f"[현재 질문]\n{obs['question']}"
    )


def query_message(history):
    return f"[공개 대화]\n{public_dialogue(history)}"
