"""What scripts/progress.py needs to know about this repository. A new design needs one line in GROUPS."""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TITLE = "opd-multilingual (OPD 다국어 논문)"
UNIT = ("작업 1개 = 큐의 작업 하나(학습, 평가, 준비를 따로 셈). `status --full`과 보고서의 숫자와 같다. "
        "`status` 짧은 화면은 학습과 그 평가를 묶은 실험으로 센다.")
LIVE = "runs-grid/progress/LIVE.md"
PATHS = ("src", "configs", "constraints")   # what plan() reads, besides scripts/
GROUPS = (
    ("v3", "크기 비교: 학생 5종과 교사, OPD와 RLVR"),
    ("v4", "reverse KL, LoRA r32, 학습률 확인"),
    ("v5", "나머지 13칸의 reverse KL"),
    ("v6", "RLVR 128 업데이트, 새 시드 재현, 응답 2,048개"),
    ("v7", "응답 길이, 보상 항, 학습률 선택"),
    ("v8", "풀이 언어를 정하는 단계"),
    ("v9", "OLMo 3, 새 시드, 태국어·스와힐리어"),
    ("v10", "같은 GPU 시간의 RLVR와 OPD"),
    ("v11", "thinking 모드, 0.6B 새 시드, Qwen2.5"),
    ("v12", "두 단계 학습의 순서(OPD와 RLVR)"),
    ("v13", "원인: 교사, 디코딩, 보상, 길이 제한"),
    ("v14", "학습에 쓰지 않은 9개 과제에서 검증"),
    ("v15", "과제별로 학습한 교사, 채점과 설정 점검"),
    ("v16", "언어 확인 보상, 긴 평가, 새 시드 확인"),
    ("v17", "두 순서의 2,048토큰 재평가"),
    ("v18", "언어가 벗어날 때만 교정하는 선택적 증류"),
    ("v19", "두 순서: 중국어·스페인어, OLMo 벵골어"),
    ("v20", "두 순서: 일본어·태국어·러시아어·프랑스어·스와힐리어"),
    ("v21", "순서 결과의 원인을 가르는 실험"),
    ("v24", "정답과 풀이 언어를 함께 보는 보상: OLMo 3와 Qwen3, 벵골어"),
    ("v25", "부록 보강: 중국어·스페인어, 단계적 언어 보상, 2,048응답"),
    ("v22", "학생 하나로 8개 언어: 멀티티처, GRPO와 RLOO, 언어군별 어댑터"),
    ("v23", "두 순서: 모델 6종 추가(OLMo 3, Gemma 4, Llama 3, Qwen2.5, Granite 4.1, Qwen3 8B) × 9개 언어"),
    ("v26", "벵골어·독일어 풀이 비율과 언어별 보상 차이, 출력 한도"),
    ("v27", "벵골어·스와힐리어·러시아어·독일어 소량 증류 강도와 언어 회복"),
    ("v28", "소량 증류 후 재학습과 언어 간 전이, 문항별 회복과 외부 평가"),
    ("v29", "벵골어·독일어 풀이 언어를 지정한 경우와 지정하지 않은 경우의 강화학습 전후 비교"),
    ("v38", "그림 1B 벵골어 동일 언어 증류 전과 1~25문항 후 매번 고정 64문항 평가"),
    ("v40", "독해 분야와 시험 언어 9개 추가, 강화학습 뒤 언어를 되돌리는 다른 방법과의 비교, 지시문을 바꾼 평가"),
    ("v39", "8개 언어를 함께 학습한 Gemma 4·Granite 4.1·Qwen2.5 추가, 공통 학습 모델 10종의 파이썬 시험 통과율"),
    ("v37", "평가 언어 10개에서 기준 언어 5개와 직접 증류를 비교하고 같은 언어군의 순위 검증"),
    ("v36", "영어·스페인어·중국어·일본어의 증류 손실에 쓰는 토큰 수를 맞춘 뒤 강화학습 100회"),
    ("v35", "영어 1·2·4문항 증류와 한 문항 반복: 8개 언어를 함께 배운 1.7B"),
    ("v34", "언어군별 anchor 1개씩(5개 언어군, 시험 언어 10개), 학생 모델 4종"),
    ("v33", "8개 언어를 함께 학습한 모델 6종 추가, 언어 비율 기준별 동시 충족률 비교"),
    ("v32", "프랑스어·일본어·태국어 소량 증류 문항 수, 영어 anchor 증류, 재학습 뒤 유지"),
    ("v31", "anchor 언어 증류: anchor 1개, 4개, 전체 8개 언어"),
    ("v30", "중국어·스페인어 소량 증류 문항 수, 영어 anchor 증류, 재학습 뒤 유지"),
)


def rows(records):
    """One row per block of the queue. records: id, block, kind, state of every task (status.task_model)."""
    from opdgrid import status
    exps, _ = status.experiments(records)
    out = {}
    for r in records:
        b = out.setdefault(r["block"], {"id": r["block"], "label": status.BLOCK_LABEL.get(r["block"], r["block"]),
                                        "group": status._version(r["block"]), "total": 0, "done": 0, "running": 0,
                                        "failed": 0, "exp_total": 0, "exp_done": 0})
        b["total"] += 1
        b["done"] += r["state"] == "done"
        b["running"] += r["state"] == "running"
        b["failed"] += r["state"] == "person"
    for x in exps:
        out[x["block"]]["exp_total"] += 1
        out[x["block"]]["exp_done"] += x["state"] == "done"
    return list(out.values())


def plan():
    """The queue of `bash scripts/run.sh`, from the CONFIG lines of scripts/grid/run.sh, without any result."""
    sys.path.insert(0, str(REPO / "src"))
    from opdgrid import grid
    paths = []
    for line in (REPO / "scripts" / "grid" / "run.sh").read_text(encoding="utf-8").splitlines():
        if line.startswith("CONFIG="):
            paths += re.findall(r"configs/[\w.-]+\.json", line.split("#")[0])
    cfg = grid.load_config(",".join(str(REPO / p) for p in paths))
    cfg["paths"]["runs"] = "no-runs-on-this-pc"
    tasks = grid.build_queue(grid.Context(cfg, root=REPO))
    keep = ("id", "label", "group", "total", "exp_total")
    return [{k: r[k] for k in keep} for r in rows([dict(id=t["id"], block=t["block"], kind=t["kind"], state="waiting")
                                                   for t in tasks])]
