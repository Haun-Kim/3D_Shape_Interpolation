"""
pick_markers.py -- 두 메쉬에서 대응점을 직접 찍어 마커 파일을 만든다.

    python pick_markers.py --source a.ply --target b.ply --out markers.txt

디스플레이가 필요하다 (WSL2 는 WSLg 가 있으면 그대로 뜬다).
화면을 못 쓰면 markers.py 문서의 형식대로 파일을 직접 작성해도 된다.
"""
import argparse
import os
import numpy as np
from mesh_io import load_mesh
from markers import pick_markers, load_markers, render_markers, report_markers


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--target', required=True)
    p.add_argument('--out', default='markers.txt')
    p.add_argument('--load', default=None,
                   help='기존 마커 파일을 불러와 이어서 편집 (생략하면 --out 이 있으면 그걸 사용)')
    p.add_argument('--render-only', action='store_true',
                   help='창을 띄우지 않고 마커 표시 이미지만 저장')
    p.add_argument('--no-image', action='store_true',
                   help='이미지 저장 생략 (창만 사용)')
    p.add_argument('--image', default=None, help='이미지 저장 경로 (기본 <out>.png)')
    p.add_argument('--view', default='front', help='카메라. front|diag|... 또는 az,el')
    p.add_argument('--size', type=int, default=500)
    a = p.parse_args()

    V0, F0 = load_mesh(a.source)
    V1, F1 = load_mesh(a.target)
    print(f'소스 {len(V0):,}정점 / {len(F0):,}면')
    print(f'타겟 {len(V1):,}정점 / {len(F1):,}면')
    src = a.load or (a.out if os.path.exists(a.out) else None)
    initial = None
    if src and os.path.exists(src):
        initial = load_markers(src, V0, V1)
        print(f'기존 마커 {len(initial)}쌍 불러옴: {src}')
        report_markers(V0, V1, initial)

    if a.render_only:
        if initial is None:
            raise SystemExit('--render-only 에는 불러올 마커 파일이 필요합니다')
        pairs = initial
    else:
        pairs = pick_markers(V0, F0, V1, F1, out_path=a.out, initial=initial)
        print(f'{len(pairs)}쌍 선택됨')

    if len(pairs) and not a.no_image:
        img = a.image or (os.path.splitext(a.out)[0] + '.png')
        p_ = render_markers(V0, F0, V1, F1, pairs, out_path=img,
                            view=a.view, size=a.size)
        print(f'마커 이미지 저장: {p_}')


if __name__ == '__main__':
    main()