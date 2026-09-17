"""
demo.py -- 3단계 결과물 생성. OBJ 시퀀스 + 지표 그래프.

데이터 루트만 아래 상수로 박아두고, 나머지는 전부 인자로 받는다.
--source 값에 따라 세부 경로가 자동으로 붙는다.

    python demo.py                                  # 합성 메쉬 (기본)
    python demo.py --source faust
    python demo.py --source faust --subject 2 --pose-a 0 --pose-b 7
    python demo.py --source dfaust --seq 50004_running_on_spot
    python demo.py --source dfaust --gender m --frame-a 0 --frame-b 40
    python demo.py --source dfaust --list           # 시퀀스 목록만 출력

WSL 참고: /mnt/d 같은 Windows 드라이브 접근은 9P 프로토콜을 거쳐 느리다.
DFAUST hdf5는 수 GB라 체감 차이가 크므로, 느리다는 경고가 뜨면
~/data 로 한 번 복사하고 --data-root 로 가리키는 편이 낫다.
"""
import argparse
import os
import time
import numpy as np

from mesh_io import (make_icosphere, make_cylinder, make_blob, bend, twist,
                     write_obj, write_obj_sequence, load_faust_pair,
                     load_dfaust, list_dfaust_sequences, load_mesh)
from markers import load_markers, save_markers, report_markers
from render import (filmstrip, comparison_strip, save_image, save_gif,
                    pick_frames, parse_view, VIEW_PRESETS)
from poisson import (ShapeInterpolator, area_ratio, singular_values,
                     flipped_faces, arap_energy)
from correspondence import (NonRigidRegistration, remesh,
                            farthest_point_indices)


# ==========================================================================
#  데이터 경로 -- 여기만 환경에 맞게 고치면 된다
# ==========================================================================

DATA_ROOT = '/mnt/d/dataset'

# DATA_ROOT 아래의 세부 경로. --source 에 따라 자동으로 붙는다.
FAUST_SUBDIR = 'MPI-FAUST/training/registrations'
DFAUST_FILE = {'f': 'DFAUST/registrations_f.hdf5',
               'm': 'DFAUST/registrations_m.hdf5'}

# ==========================================================================


def resolve(root, *parts):
    return os.path.join(os.path.expanduser(root), *parts)


def require(path, what):
    """경로 확인 + 실패 시 어디서 끊겼는지 진단."""
    if os.path.exists(path):
        return path
    print(f'\n[경로 오류] {what} 를 찾을 수 없습니다.')
    print(f'  경로: {path}')
    cur = path
    while cur not in ('/', '') and not os.path.exists(cur):
        cur = os.path.dirname(cur)
    print(f'  존재하는 가장 깊은 상위: {cur or "/"}')
    if os.path.isdir(cur):
        try:
            print(f'  그 안의 항목: {sorted(os.listdir(cur))[:15]}')
        except PermissionError:
            print('  (권한 없음)')
    parts = path.split('/')
    if path.startswith('/mnt/') and len(parts) > 2 and not os.path.isdir('/mnt/' + parts[2]):
        d = parts[2]
        print(f'  힌트: /mnt/{d} 가 마운트되지 않았습니다.')
        print(f'        sudo mkdir -p /mnt/{d} && sudo mount -t drvfs {d.upper()}: /mnt/{d}')
    raise SystemExit(1)


def io_speed_warning(path):
    """Windows 드라이브면 읽기 속도를 재고 느리면 경고."""
    if not path.startswith('/mnt/'):
        return
    try:
        target = path
        if os.path.isdir(path):
            for root, _, files in os.walk(path):
                if files:
                    target = os.path.join(root, files[0])
                    break
        size = os.path.getsize(target)
        if size < (1 << 20):
            return
        n = min(size, 32 << 20)
        t0 = time.perf_counter()
        with open(target, 'rb') as fh:
            fh.read(n)
        mbps = (n / 1024 ** 2) / max(time.perf_counter() - t0, 1e-9)
        print(f'  [WSL] Windows 드라이브 읽기 {mbps:.0f} MB/s')
        if mbps < 150:
            print('  [WSL] 느립니다. 리눅스 쪽으로 복사하면 훨씬 빨라집니다:')
            print(f'        mkdir -p ~/data && cp -r {os.path.dirname(target)} ~/data/')
            print('        이후 --data-root ~/data 로 실행')
    except Exception:
        pass


# ==========================================================================

def load(a):
    """(V0, V1, F, ground_truth or None, 설명) 반환."""
    if a.source == 'faust':
        d = require(resolve(a.data_root, FAUST_SUBDIR), 'FAUST registrations 디렉터리')
        io_speed_warning(d)
        sb = a.subject_b if a.subject_b is not None else a.subject_a
        V0, V1, F = load_faust_pair(d, a.subject_a, a.pose_a, sb, a.pose_b)
        kind = ('같은 사람/다른 포즈 (회전 지배적)' if sb == a.subject_a and a.pose_b != a.pose_a
                else '다른 사람/같은 포즈 (신축 지배적)' if sb != a.subject_a and a.pose_b == a.pose_a
                else '다른 사람/다른 포즈' if sb != a.subject_a else '동일 메쉬')
        return V0, V1, F, None, \
            (f'FAUST  subject {a.subject_a} pose {a.pose_a}  ->  '
             f'subject {sb} pose {a.pose_b}\n{kind}')

    if a.source == 'dfaust':
        h5 = require(resolve(a.data_root, DFAUST_FILE[a.gender]),
                     f'DFAUST registrations ({a.gender})')
        io_speed_warning(h5)
        avail = list_dfaust_sequences(h5)
        if a.list:
            print(f'\n{h5}\n시퀀스 {len(avail)}개:')
            for s in avail:
                print(f'  {s}')
            raise SystemExit(0)
        seq_name = a.seq or avail[0]
        if seq_name not in avail:
            print(f'\n[시퀀스 오류] "{seq_name}" 없음. 사용 가능 {len(avail)}개 중 앞 20개:')
            for s in avail[:20]:
                print(f'  {s}')
            print('\n전체 목록은 --list 로 확인하세요.')
            raise SystemExit(1)
        seq, F = load_dfaust(h5, seq_name)
        i, j = a.frame_a, min(a.frame_b, len(seq) - 1)
        return seq[i], seq[j], F, seq[i:j + 1], \
            f'DFAUST {seq_name}, frame {i} -> {j} (시퀀스 길이 {len(seq)})'

    if a.source == 'files':
        # ---- 임의의 두 메쉬 파일 ----
        if not a.source_mesh or not a.target_mesh:
            raise SystemExit('--source-mesh 와 --target-mesh 를 모두 지정하세요')
        V0, F0 = load_mesh(a.source_mesh)
        V1, F1 = load_mesh(a.target_mesh)
        print(f'소스 {os.path.basename(a.source_mesh)}: '
              f'{len(V0):,}정점 / {len(F0):,}면')
        print(f'타겟 {os.path.basename(a.target_mesh)}: '
              f'{len(V1):,}정점 / {len(F1):,}면')

        same = (V0.shape == V1.shape and F0.shape == F1.shape
                and np.array_equal(F0, F1))
        if same and not a.force_register:
            print('연결성이 동일합니다 -> 정합 생략 (--force-register 로 강제 가능)')
            return V0, V1, F0, None, '파일 두 개 (연결성 동일)'

        # 정합 결과 캐시
        cache = a.save_registered or os.path.join(
            os.path.expanduser(a.out), 'registered_source.obj')
        if a.use_cached and os.path.exists(cache):
            X, _ = load_mesh(cache)
            if X.shape == V0.shape:
                print(f'캐시 사용: {cache}')
                return V0, X, F0, None, '파일 두 개 (캐시된 정합 결과)'
            print(f'캐시 정점 수 불일치 -> 재정합')

        if a.markers_file:
            mk = load_markers(a.markers_file, V0, V1)
        else:
            print('[경고] --markers-file 이 없습니다. 강체 정렬만으로 시작하므로')
            print('       포즈 차이가 크면 실패합니다. pick_markers.py 로 찍으세요.')
            mk = None
        if mk is not None:
            report_markers(V0, V1, mk)

        reg = NonRigidRegistration(V0, F0, V1, F1, mk)
        X = reg.fit(verbose=True)
        e = reg.surface_error(X)
        print(f'정합 완료 {reg.fit_time:.2f}s  표면오차 {e["rel_mean"]*100:.3f}% '
              f'(최대 {e["max"]/reg.scale*100:.2f}%)')
        os.makedirs(os.path.dirname(os.path.abspath(cache)) or '.', exist_ok=True)
        write_obj(cache, X, F0)
        print(f'정합 결과 저장: {cache}')
        return V0, X, F0, None, '파일 두 개 (비강체 정합 후 보간)'

    if a.source == 'remesh':
        # 연결성이 다른 두 메쉬 -> 비강체 정합으로 대응을 만든 뒤 보간
        from mesh_io import make_blob
        V0, F0 = make_blob(subdiv=4)
        V1_true = twist(V0, angle_per_unit=1.0)
        V1, F1 = remesh(V1_true, F0, ratio=a.remesh_ratio)
        src = farthest_point_indices(V0, a.markers)
        tgt = [int(np.argmin(np.linalg.norm(V1 - V1_true[i], axis=1))) for i in src]

        print(f'소스 {len(V0):,}정점/{len(F0):,}면  ->  '
              f'타겟 {len(V1):,}정점/{len(F1):,}면 (연결성 다름)')
        print(f'마커 {a.markers}개로 비강체 정합 중...')
        reg = NonRigidRegistration(V0, F0, V1, F1, np.stack([src, tgt], 1))
        X = reg.fit(verbose=True)
        e = reg.surface_error(X)
        print(f'정합 완료 {reg.fit_time:.2f}s  표면오차 {e["rel_mean"]*100:.3f}%  '
              f'의미오차 {np.linalg.norm(X-V1_true,axis=1).mean()/reg.scale*100:.2f}%')
        return V0, X, F0, None, '대응 생성 후 보간 (연결성이 다른 메쉬)'

    if a.synthetic == 'bend':
        V0, F = make_cylinder()
        return V0, bend(V0, curvature=1.5), F, None, '합성: 원통 굽힘'
    if a.synthetic == 'twist':
        V0, F = make_icosphere(4)
        return V0, twist(V0, angle_per_unit=1.5), F, None, '합성: 구 비틀림'
    V0, F = make_icosphere(4)
    return V0, 1.8 * V0, F, None, '합성: 균일 스케일'


def evaluate(interp, F, V0, n):
    rows = []
    for t in np.linspace(0, 1, n):
        Xr, Xl = interp(t), interp.linear(t)
        svr = singular_values(V0, F, Xr)[:, :2]
        svl = singular_values(V0, F, Xl)[:, :2]
        rows.append(dict(
            t=float(t),
            area_rot=area_ratio(F, Xr, V0), area_lin=area_ratio(F, Xl, V0),
            min_sv_rot=float(svr[:, 1].min()), min_sv_lin=float(svl[:, 1].min()),
            arap_rot=arap_energy(V0, F, Xr), arap_lin=arap_energy(V0, F, Xl),
            flip_rot=flipped_faces(V0, F, Xr), flip_lin=flipped_faces(V0, F, Xl),
        ))
    return rows


def ground_truth_error(interp, gt):
    """DFAUST 전용: 실제 중간 프레임 대비 정점 오차 (평행이동 제거)."""
    T = len(gt) - 1
    out = []
    for k in range(1, T):
        t, ref = k / T, gt[k]
        for name, X in (('rot', interp(t)), ('lin', interp.linear(t))):
            e = np.linalg.norm((X - X.mean(0)) - (ref - ref.mean(0)), axis=1)
            out.append((t, name, float(e.mean()), float(e.max())))
    return out


def plot(rows, out_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    t = [r['t'] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, (kr, kl, title) in zip(ax, [
            ('area_rot', 'area_lin', 'Surface area ratio'),
            ('min_sv_rot', 'min_sv_lin', 'Min singular value (compression)'),
            ('arap_rot', 'arap_lin', 'ARAP energy')]):
        a.plot(t, [r[kr] for r in rows], 'o-', label='rotation interp.', lw=2)
        a.plot(t, [r[kl] for r in rows], 's--', label='linear interp.', lw=2)
        a.set_title(title)
        a.set_xlabel('t')
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    ax[0].axhline(1.0, color='gray', ls=':', lw=1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    return out_path


def parse_args():
    p = argparse.ArgumentParser(
        description='3차원 모델 형태 보간 데모',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--source', default='synthetic',
                   choices=['synthetic', 'faust', 'dfaust', 'remesh', 'files'])
    # 임의 파일 (--source files)
    p.add_argument('--source-mesh', help='소스 메쉬 파일 (.ply/.obj/.stl 등)')
    p.add_argument('--target-mesh', help='타겟 메쉬 파일')
    p.add_argument('--markers-file', help='마커 파일 (pick_markers.py 로 생성)')
    p.add_argument('--save-registered', help='정합 결과 저장 경로 (기본 out/registered_source.obj)')
    p.add_argument('--use-cached', action='store_true',
                   help='정합 결과 캐시가 있으면 재사용')
    p.add_argument('--force-register', action='store_true',
                   help='연결성이 같아도 정합 수행')
    p.add_argument('--data-root', default=DATA_ROOT,
                   help='데이터 루트. 세부 경로는 --source 에 따라 자동으로 붙음')
    # FAUST
    p.add_argument('--subject-a', '--subject', type=int, default=0,
                   dest='subject_a', help='FAUST 시작 피험자 0~9')
    p.add_argument('--subject-b', type=int, default=None, dest='subject_b',
                   help='FAUST 끝 피험자 0~9 (생략하면 --subject-a 와 동일)')
    p.add_argument('--pose-a', type=int, default=0, help='FAUST 시작 포즈 0~9')
    p.add_argument('--pose-b', type=int, default=3, help='FAUST 끝 포즈 0~9')
    # DFAUST
    p.add_argument('--gender', default='f', choices=['f', 'm'])
    p.add_argument('--seq', default='', help='DFAUST 시퀀스명 (비우면 첫 번째)')
    p.add_argument('--frame-a', type=int, default=0)
    p.add_argument('--frame-b', type=int, default=30)
    p.add_argument('--list', action='store_true', help='DFAUST 시퀀스 목록만 출력')
    # 합성
    p.add_argument('--synthetic', default='bend', choices=['bend', 'twist', 'scale'])
    # 대응 (--source remesh)
    p.add_argument('--markers', type=int, default=32, help='비강체 정합 마커 수')
    p.add_argument('--remesh-ratio', type=float, default=0.45,
                   help='타겟 데시메이션 비율 (연결성 파괴 정도)')
    # 출력
    p.add_argument('--frames', type=int, default=21)
    p.add_argument('--out', default='out')
    p.add_argument('--no-obj', action='store_true', help='OBJ 시퀀스 저장 생략')
    # 필름스트립
    p.add_argument('--view', default='front',
                   help="카메라. 프리셋 " + '|'.join(sorted(VIEW_PRESETS))
                        + " 또는 'az,el' (도). FAUST 인체는 front, 동물은 diag")
    p.add_argument('--strip-frames', type=int, default=None,
                   help='그림에 넣을 프레임 수 (기본: --frames 와 동일)')
    p.add_argument('--strip-size', type=int, default=300, help='칸 하나의 픽셀 크기')
    p.add_argument('--strip-cols', type=int, default=None, help='필름스트립 열 수')
    p.add_argument('--no-strip', action='store_true', help='그림 생성 생략')
    p.add_argument('--no-gif', action='store_true', help='GIF 생성 생략')
    p.add_argument('--gif-size', type=int, default=400, help='GIF 픽셀 크기')
    p.add_argument('--fps', type=int, default=12, help='GIF 초당 프레임')
    return p.parse_args()


def main():
    a = parse_args()
    print('=' * 66)
    V0, V1, F, gt, desc = load(a)
    print(desc)
    print(f'{len(V0):,}정점 / {len(F):,}면')
    print('=' * 66)

    t0 = time.perf_counter()
    interp = ShapeInterpolator(V0, V1, F)
    t_setup = time.perf_counter() - t0

    t0 = time.perf_counter()
    seq = interp.sequence(a.frames)
    t_seq = time.perf_counter() - t0

    print(f'사전계산  {t_setup*1000:8.1f} ms  ')
    # print(f'사전계산  {t_setup*1000:8.1f} ms  '
    #           f'(인수분해 {interp.recon.factorization_time*1000:.1f} ms)')
    print(f'{a.frames}프레임  {t_seq*1000:8.1f} ms  '
          f'(프레임당 {t_seq/a.frames*1000:.2f} ms)')
    total = t_setup + t_seq
    print(f'총계      {total:8.3f} 초 ')
    # print(f'총계      {total:8.3f} 초   -> 목표 2초 {"충족" if total < 2 else "초과"}')

    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    if not a.no_obj:
        ts = np.linspace(0, 1, a.frames)
        write_obj_sequence(os.path.join(out, 'rotation'), seq, F, 'rot')
        write_obj_sequence(os.path.join(out, 'linear'),
                           [interp.linear(t) for t in ts], F, 'lin')

        # 입력 원본. rot_000 / rot_{last} 와 같지만, 프레임 수를 바꿔도
        # 파일명이 안 변해서 비교할 때 헷갈리지 않는다.
        d = os.path.join(out, 'input')
        os.makedirs(d, exist_ok=True)
        write_obj(os.path.join(d, 'source.obj'), V0, F)
        write_obj(os.path.join(d, 'target.obj'), V1, F)

        # DFAUST 정답: 실제 중간 프레임을 출력과 같은 t 로 리샘플해서 저장한다.
        # gt_005.obj / rot_005.obj / lin_005.obj 가 같은 t 가 되므로
        # 세 폴더를 나란히 놓고 프레임 단위로 비교할 수 있다.
        if gt is not None:
            idx = np.clip(np.round(ts * (len(gt) - 1)).astype(int), 0, len(gt) - 1)
            write_obj_sequence(os.path.join(out, 'groundtruth'),
                               [gt[i] for i in idx], F, 'gt')

    rows = evaluate(interp, F, V0, min(a.frames, 11))
    print(f'\n{"t":>5} | {"면적비 회전/선형":>19} | {"최소σ2 회전/선형":>19} | {"뒤집힘":>11}')
    print('-' * 66)
    for r in rows:
        print(f"{r['t']:>5.2f} | {r['area_rot']:>9.3f}{r['area_lin']:>10.3f} | "
              f"{r['min_sv_rot']:>9.3f}{r['min_sv_lin']:>10.3f} | "
              f"{r['flip_rot']:>5d}{r['flip_lin']:>6d}")

    if gt is not None:
        err = ground_truth_error(interp, gt)
        mr = np.mean([e[2] for e in err if e[1] == 'rot'])
        ml = np.mean([e[2] for e in err if e[1] == 'lin'])
        print(f'\n실제 중간 프레임 대비 평균 정점 오차 ({len(gt)-2}프레임):')
        print(f'  회전 보간 {mr:.5f}')
        print(f'  선형 보간 {ml:.5f}')
        print(f'  개선      {100*(1-mr/ml):.1f}%')

    # ---- 필름스트립 (논문 그림) ----
    if not a.no_strip:
        n_strip = a.strip_frames or a.frames
        ts = np.linspace(0, 1, n_strip)
        rot = [interp(t) for t in ts]
        lin = [interp.linear(t) for t in ts]
        col = [f't={t:.2f}' for t in ts]
        try:
            img = comparison_strip(
                [rot, lin], F, view=a.view, size=a.strip_size,
                row_labels=['Ours', 'Linear'], col_labels=col)
            pth = save_image(os.path.join(out, 'comparison.png'), img)
            img2 = filmstrip(rot, F, view=a.view, size=a.strip_size,
                             labels=col, cols=a.strip_cols)
            pth2 = save_image(os.path.join(out, 'filmstrip.png'), img2)
            strips = [os.path.basename(pth), os.path.basename(pth2)]
            if not a.no_gif:
                try:
                    g = save_gif(os.path.join(out, 'animation.gif'), seq, F,
                                 view=a.view, size=a.gif_size, fps=a.fps)
                    strips.append(os.path.basename(g))
                except ImportError:
                    print('  [참고] GIF 는 Pillow 가 필요합니다: pip install pillow')
            if gt is not None:
                idx = np.clip(np.round(ts * (len(gt) - 1)).astype(int),
                              0, len(gt) - 1)
                img3 = comparison_strip(
                    [[gt[i] for i in idx], rot, lin], F, view=a.view,
                    size=a.strip_size,
                    row_labels=['Ground truth', 'Ours', 'Linear'],
                    col_labels=col)
                strips.append(os.path.basename(
                    save_image(os.path.join(out, 'comparison_gt.png'), img3)))
        except Exception as ex:
            print(f'[경고] 필름스트립 생성 실패: {type(ex).__name__}: {ex}')
            strips = []
    else:
        strips = []

    p = plot(rows, os.path.join(out, 'metrics.png'))
    print(f'\n출력: {os.path.abspath(out)}')
    if not a.no_obj:
        print('  input/source.obj, target.obj   입력 원본')
        print(f'  rotation/rot_000~{a.frames-1:03d}.obj      제안 방법')
        print(f'  linear/lin_000~{a.frames-1:03d}.obj        선형 보간 (베이스라인)')
        if gt is not None:
            print(f'  groundtruth/gt_000~{a.frames-1:03d}.obj   실제 중간 프레임')
    for f in strips:
        print(f'  {f}')
    if p:
        print('  metrics.png')


if __name__ == '__main__':
    main()