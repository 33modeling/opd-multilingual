# 그림 확인과 재생성

[전체 그림](README.md) · [파일별 색인](files.md) · [검증 목록](verified.json) · [실행 코드](render.py)

GitHub에서 그림을 읽을 때는 설치가 필요 없다. 각 페이지의 **크게 보기**는 SVG 원본을 열고 **Archify 원본**은 구성 요소, 연결선, 설명과 코드 출처를 담은 JSON을 연다.

## 저장소의 그림 검증

Python 3.10 이상과 Git을 사용한다. 저장소 최상위에서 실행한다. 코드 출처를 확인하려면 [그림을 그릴 때의 커밋](https://github.com/33modeling/opd-multilingual/tree/756ed0a5a982388d0e97ece421fcf5cfa98f9064)이 로컬 Git 이력에 있어야 한다.

```sh
python3 docs/archify/render.py --check
```

그림과 원본의 SHA-256, SVG 구조, 인용한 파일과 줄 범위, 문서 간 링크와 파일 색인을 검사한다. 실험 결과나 외부 사이트의 접속 상태를 검사하는 명령은 아니다.

## 대화형 그림 열기

[Archify 3.5.0](https://github.com/tt-a1i/archify/tree/4e9bcf344738873b4ae4601aee8be5a47262ddfa/archify)을 프로젝트 안에 설치한다. 처음 한 번 GitHub에 접속한다. 그림을 만들 때는 Node.js 18 이상과 Chrome 또는 Chromium을 사용한다. 브라우저 위치를 자동으로 찾지 못하면 `ARCHIFY_CHROME`에 실행 파일 경로를 지정한다.

```sh
python3 docs/archify/render.py --install
python3 docs/archify/render.py --render opd-v28
```

`.archify/index.html`을 브라우저로 열면 전체 구조도와 생성한 그림을 볼 수 있다. 모든 그림을 만들려면 다음 명령을 실행한다.

```sh
python3 docs/archify/render.py --render all
```

각 그림을 순서대로 검사하고 브라우저에서 확인한 뒤 HTML과 SVG를 `.archify/`에 쓴다. 이 명령은 서버를 열거나 학습을 시작하지 않는다. 설치 경로 `.agents/skills/archify/`와 작업 경로 `.archify/`는 Git에서 제외한다.

## 그림을 수정할 때

`specs/`에서 해당 그림의 문구와 코드 출처를 함께 수정한다. 재생성한 SVG를 검토한 뒤 `images/`의 같은 이름 파일과 교체한다. 바뀐 그림의 JSON과 SVG 해시를 `verified.json`에 반영하고 검증 명령을 다시 실행한다. 코드 기준을 옮길 때는 인용한 줄과 파일 색인도 새 커밋과 대조한다.

[Archify 라이선스와 고지](https://github.com/tt-a1i/archify/blob/4e9bcf344738873b4ae4601aee8be5a47262ddfa/archify/NOTICE) · [포함된 서체 라이선스](https://github.com/tt-a1i/archify/blob/4e9bcf344738873b4ae4601aee8be5a47262ddfa/archify/assets/JetBrainsMono-OFL.txt)
