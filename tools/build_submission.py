"""Package source, unchanged input data, and frozen models; never train/evaluate."""
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/submission-2026-11-30'
PREFIX = 'jamsil-subway-demand-forecasting/'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    source = {}
    for name in tracked:
        p = Path(name)
        if not name or not (ROOT / p).is_file():
            continue
        if p.parts[0] in {'src', 'tools', 'configs', 'tests', 'docs', 'reports'} or name.startswith('requirements') or name in {'README.md', 'CONTRIBUTING.md', '.gitignore', 'AGENTS.md'}:
            if p.suffix.lower() in {'.pdf', '.zip'}:
                continue
            source[name] = (ROOT / p).read_bytes()
    source['README_PROJECT.md'] = source.pop('README.md')
    source['README.md'] = (ROOT / 'docs/SUBMISSION_README.md').read_bytes()
    plan = json.loads((ROOT / 'configs/final_evaluation.json').read_text(encoding='utf-8'))
    models = {}
    for name, spec in plan['models'].items():
        for path, digest in spec['sha256'].items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
        run = ROOT / spec['run']
        for filename in ['config.json', 'preprocessor.json', 'report.json']:
            p = run / filename
            models[p.relative_to(ROOT).as_posix()] = p.read_bytes()
        for p in (run / spec['subdirectory']).iterdir():
            if p.is_file():
                models[p.relative_to(ROOT).as_posix()] = p.read_bytes()
        cfg = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        cfg['models'] = [name.lower()]
        cfg['windows'] = [3 if name == 'RF' else 14]
        source[f'configs/submission_{name.lower()}.json'] = json.dumps(cfg, ensure_ascii=False, indent=2).encode('utf-8')
        if name == 'LSTM':
            cfg['require_gpu'] = False
            source['configs/submission_lstm_cpu.json'] = json.dumps(cfg, ensure_ascii=False, indent=2).encode('utf-8')
    for p in (ROOT / 'outputs/final-evaluation-2026-11-11').iterdir():
        if p.is_file():
            models['submission_results/final-evaluation-2026-11-11/' + p.name] = p.read_bytes()
    data = {}
    raw = ROOT.parent / '인공지능공학 과제용'
    for filename in ['종합운동장역_2024-2025_모델입력_경기결합.csv', 'KBO원천데이터_정리.csv', '종합운동장역_2·9호선_2024-2025_1-12월_시간대별.csv']:
        data['data/raw/' + filename] = (raw / filename).read_bytes()
    holiday = 'data/reference/holidays_2024_2025.json'
    source[holiday] = (ROOT / holiday).read_bytes()
    expected = json.loads((ROOT / 'reports/metrics/final_evaluation.json').read_text(encoding='utf-8'))['sources']
    assert hashlib.sha256(data['data/raw/종합운동장역_2024-2025_모델입력_경기결합.csv']).hexdigest() == expected['joined_sha256']
    assert hashlib.sha256(data['data/raw/KBO원천데이터_정리.csv']).hexdigest() == expected['kbo_sha256']
    combined = {**source, **data, **models}
    manifest = {'code_commit': commit, 'github': 'https://github.com/sangmin65/jamsil-subway-demand-forecasting',
                'branch': 'feat/initial-experiment-setup', 'date': '2026-11-30',
                'files': {k: {'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()} for k, v in sorted(combined.items())}}
    source['SUBMISSION_MANIFEST.json'] = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
    combined.update(source)
    for filename, files in [('source_code.zip', source), ('data.zip', data), ('final_models.zip', models), ('submission_all.zip', combined)]:
        target = OUT / filename
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
            for name, value in sorted(files.items()):
                z.writestr(PREFIX + name, value)
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
            for name, value in files.items():
                assert z.read(PREFIX + name) == value
        print(filename, len(files), target.stat().st_size)
    (OUT / '제출란_붙여넣기.txt').write_text('인공지능공학 3팀 — 종합운동장역 다음 날 수요 예측\n\n코드·데이터·저장 모델 통합본: submission_all.zip\n분리 제출: source_code.zip / data.zip / final_models.zip\n학습: src/experiment.py\n모델 정의: src/models.py\n데이터 로딩·전처리: src/dataset.py\n보조 함수: src/evaluation.py, src/losses.py, src/baselines.py\n실행 환경: requirements.txt 및 CPU/GPU requirements lock 파일\n실행 방법: 압축본 루트 README.md\n\nGitHub: https://github.com/sangmin65/jamsil-subway-demand-forecasting\n제출 브랜치: https://github.com/sangmin65/jamsil-subway-demand-forecasting/tree/feat/initial-experiment-setup\n코드 버전: '+commit+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
