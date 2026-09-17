"""
mesh_io.py -- 의존성 없는 메쉬 I/O + 합성 테스트 메쉬.

numpy 외 추가 의존성 없음 (DFAUST 로더만 h5py 필요).
"""
import os
import re
import numpy as np

# --------------------------------------------------------------------------
# PLY 읽기 (FAUST registration은 binary_little_endian PLY)
# --------------------------------------------------------------------------

_PLY_NP = {
    'char': 'i1', 'uchar': 'u1', 'int8': 'i1', 'uint8': 'u1',
    'short': 'i2', 'ushort': 'u2', 'int16': 'i2', 'uint16': 'u2',
    'int': 'i4', 'uint': 'u4', 'int32': 'i4', 'uint32': 'u4',
    'float': 'f4', 'double': 'f8', 'float32': 'f4', 'float64': 'f8',
}


def read_ply(path):
    """PLY 파일에서 (V, F)를 읽는다.

    plyfile -> trimesh -> 내장 폴백 순으로 시도한다.
    가능하면 plyfile을 설치하세요 (`pip install plyfile`).
    내장 폴백은 이런 라이브러리를 못 쓰는 환경을 위한 것이지 기본 경로가 아니다.

    Returns
    -------
    V : (n, 3) float64
    F : (m, 3) int32
    """
    try:
        from plyfile import PlyData
        pd = PlyData.read(path)
        v = pd['vertex'].data
        V = np.stack([v['x'], v['y'], v['z']], axis=1).astype(np.float64)
        raw = pd['face'].data
        key = raw.dtype.names[0]          # vertex_indices / vertex_index
        idx = raw[key]
        try:
            F = np.stack(idx).astype(np.int32)          # 전부 삼각형
        except ValueError:
            F = np.asarray([(p[0], p[j], p[j + 1])      # 다각형 섞임 -> 부채꼴
                            for p in idx for j in range(1, len(p) - 1)],
                           dtype=np.int32)
        return V, F
    except ImportError:
        pass

    try:
        import trimesh
        m = trimesh.load(path, process=False, force='mesh')
        return np.asarray(m.vertices, dtype=np.float64), \
               np.asarray(m.faces, dtype=np.int32)
    except ImportError:
        pass

    return _read_ply_builtin(path)


def _read_ply_builtin(path):
    """의존성 없는 폴백 파서. read_ply를 쓰세요.

    binary_little_endian / binary_big_endian / ascii,
    헤더 주석, 추가 정점 속성(법선/색상), 다각형 면을 처리한다.
    """
    with open(path, 'rb') as fh:
        if fh.readline().strip() != b'ply':
            raise ValueError(f'{path}: PLY 파일이 아님')

        fmt = None
        elements = []           # [(name, count, [(prop_type, prop_name), ...])]
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f'{path}: end_header 없음')
            toks = line.decode('ascii', 'replace').strip().split()
            if not toks:
                continue
            if toks[0] == 'format':
                fmt = toks[1]
            elif toks[0] == 'element':
                elements.append((toks[1], int(toks[2]), []))
            elif toks[0] == 'property':
                if toks[1] == 'list':
                    elements[-1][2].append(('list', toks[2], toks[3], toks[4]))
                else:
                    elements[-1][2].append(('scalar', toks[1], toks[2]))
            elif toks[0] == 'end_header':
                break

        if fmt == 'ascii':
            return _read_ply_ascii(fh, elements)
        if fmt == 'binary_little_endian':
            return _read_ply_binary(fh, elements, '<')
        if fmt == 'binary_big_endian':
            return _read_ply_binary(fh, elements, '>')
        raise ValueError(f'{path}: 지원하지 않는 PLY 포맷 {fmt}')


def _read_ply_binary(fh, elements, endian):
    V = F = None
    for name, count, props in elements:
        has_list = any(p[0] == 'list' for p in props)
        if not has_list:
            dt = np.dtype([(p[2], endian + _PLY_NP[p[1]]) for p in props])
            data = np.frombuffer(fh.read(dt.itemsize * count), dtype=dt)
            if name == 'vertex':
                V = np.stack([data['x'], data['y'], data['z']], axis=1).astype(np.float64)
        else:
            # face: 보통 "property list uchar int vertex_indices" 하나뿐
            _, cnt_t, idx_t, _ = props[0]
            cnt_dt = np.dtype(endian + _PLY_NP[cnt_t])
            idx_dt = np.dtype(endian + _PLY_NP[idx_t])
            faces = []
            for _ in range(count):
                k = int(np.frombuffer(fh.read(cnt_dt.itemsize), dtype=cnt_dt)[0])
                idx = np.frombuffer(fh.read(idx_dt.itemsize * k), dtype=idx_dt)
                # 다각형이면 부채꼴 삼각분할
                for j in range(1, k - 1):
                    faces.append((idx[0], idx[j], idx[j + 1]))
            if name == 'face':
                F = np.asarray(faces, dtype=np.int32)
    return V, F


def _read_ply_ascii(fh, elements):
    tokens = fh.read().decode('ascii', 'replace').split()
    pos = 0
    V = F = None
    for name, count, props in elements:
        if any(p[0] == 'list' for p in props):
            faces = []
            for _ in range(count):
                k = int(tokens[pos]); pos += 1
                idx = [int(tokens[pos + j]) for j in range(k)]; pos += k
                for j in range(1, k - 1):
                    faces.append((idx[0], idx[j], idx[j + 1]))
            if name == 'face':
                F = np.asarray(faces, dtype=np.int32)
        else:
            nprop = len(props)
            block = np.asarray(tokens[pos:pos + count * nprop], dtype=np.float64)
            pos += count * nprop
            block = block.reshape(count, nprop)
            names = [p[2] for p in props]
            if name == 'vertex':
                V = block[:, [names.index('x'), names.index('y'), names.index('z')]].copy()
    return V, F


def load_mesh(path):
    """임의 형식 메쉬 로더. .ply/.obj/.stl/.off 등.

    trimesh 가 있으면 그걸 쓰고, 없으면 PLY/OBJ 만 내장 파서로 처리한다.
    """
    path = os.path.expanduser(str(path))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()

    try:
        import trimesh
        m = trimesh.load(path, process=False, force='mesh')
        V = np.asarray(m.vertices, dtype=np.float64)
        F = np.asarray(m.faces, dtype=np.int32)
        if len(F) == 0:
            raise ValueError(f'{path}: 삼각형이 없습니다 (점군인가요?)')
        return V, F
    except ImportError:
        pass

    if ext == '.ply':
        return read_ply(path)
    if ext == '.obj':
        return read_obj(path)
    raise ValueError(f'{ext} 를 읽으려면 trimesh 가 필요합니다: pip install trimesh')


def read_obj(path):
    """최소 OBJ 리더 (v / f 만). 다각형 면은 부채꼴 삼각분할."""
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith('v '):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                idx = [int(t.split('/')[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(V) + i for i in idx]
                for j in range(1, len(idx) - 1):
                    F.append((idx[0], idx[j], idx[j + 1]))
    return np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int32)


def write_obj(path, V, F):
    """OBJ로 저장 (뷰어/블렌더용). F는 0-based."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        np.savetxt(fh, V, fmt='v %.6f %.6f %.6f')
        np.savetxt(fh, F + 1, fmt='f %d %d %d')


def write_obj_sequence(out_dir, V_list, F, prefix='frame'):
    """보간 결과 시퀀스를 OBJ 여러 장으로 저장."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i, V in enumerate(V_list):
        p = os.path.join(out_dir, f'{prefix}_{i:03d}.obj')
        write_obj(p, V, F)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------
# FAUST / DFAUST
# --------------------------------------------------------------------------

def load_faust_registration(root, subject, pose):
    """FAUST training registration 한 장을 읽는다.

    파일명 규칙: tr_reg_NNN.ply,  NNN = subject*10 + pose  (0~99)
    subject, pose 가 각각 0~9 이므로 NNN 의 최댓값은 99다.
    즉 세 자리 중 첫 자리는 항상 0 이고, 실질적으로 tr_reg_0SP.ply 형태다.

        subject=0, pose=3 -> tr_reg_003.ply
        subject=2, pose=7 -> tr_reg_027.ply
        subject=9, pose=9 -> tr_reg_099.ply

    root: `MPI-FAUST/training/registrations` 디렉터리
    """
    if not (0 <= subject <= 9 and 0 <= pose <= 9):
        raise ValueError(f'subject/pose 는 0~9 여야 합니다: ({subject}, {pose})')
    idx = subject * 10 + pose
    path = os.path.join(root, f'tr_reg_{idx:03d}.ply')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} 없음. MPI-FAUST/training/registrations 경로를 확인하세요.')
    return read_ply(path)


def load_faust_pair(root, subject_a=0, pose_a=0, subject_b=None, pose_b=3):
    """FAUST 두 장을 읽는다. 사람이 달라도 된다.

    subject_b 를 생략하면 subject_a 와 같은 사람으로 본다.

    FAUST registration 은 100장 전부가 같은 6,890정점 위상을 공유하므로,
    사람이 달라져도 대응은 여전히 항등이다. 따라서 세 종류의 보간이 가능하다:

      같은 사람 / 다른 포즈  -> 순수 관절 운동 (회전 지배적)
      다른 사람 / 같은 포즈  -> 순수 체형 변화 (신축 지배적)
      다른 사람 / 다른 포즈  -> 둘 다

    회전 보간의 이점은 국소 회전량에 비례하므로, 이 세 가지를 나눠서
    측정하면 논문 실험의 축이 하나 생긴다.
    """
    if subject_b is None:
        subject_b = subject_a
    Va, Fa = load_faust_registration(root, subject_a, pose_a)
    Vb, Fb = load_faust_registration(root, subject_b, pose_b)
    assert Fa.shape == Fb.shape and np.array_equal(Fa, Fb), \
        'FAUST registration 의 연결성이 다릅니다. scans 를 잘못 읽었는지 확인하세요.'
    return Va, Vb, Fa


def load_dfaust(h5_path, seq_name, frames=None):
    """DFAUST registration hdf5에서 시퀀스를 읽는다.

    h5_path : registrations_f.hdf5 또는 registrations_m.hdf5
    seq_name: 예) '50004_running_on_spot'
    frames  : None이면 전체, 아니면 프레임 인덱스 리스트

    Returns  V_seq (T, 6890, 3), F (13776, 3)
    """
    import h5py
    with h5py.File(h5_path, 'r') as fh:
        if seq_name not in fh:
            raise KeyError(
                f"'{seq_name}' 없음. 사용 가능: {[k for k in fh.keys()][:20]} ...")
        arr = fh[seq_name][()]                 # (6890, 3, T)
        F = fh['faces'][()].astype(np.int32)   # (13776, 3)
    V_seq = np.transpose(arr, (2, 0, 1)).astype(np.float64)
    if frames is not None:
        V_seq = V_seq[list(frames)]
    return V_seq, F


def list_dfaust_sequences(h5_path):
    import h5py
    with h5py.File(h5_path, 'r') as fh:
        return sorted(k for k in fh.keys() if k != 'faces')


# --------------------------------------------------------------------------
# 합성 테스트 메쉬 (데이터셋 승인 기다리는 동안 바로 개발 시작용)
# --------------------------------------------------------------------------

def make_icosphere(subdiv=3):
    """정이십면체 세분으로 구면 메쉬 생성.

    subdiv=3 -> 642정점/1280면, subdiv=5 -> 10242정점/20480면 (FAUST와 비슷한 규모)
    """
    t = (1.0 + 5.0 ** 0.5) / 2.0
    V = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ], dtype=np.float64)
    F = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)

    for _ in range(subdiv):
        V, F = _subdivide(V, F)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V, F


def _subdivide(V, F):
    """1-to-4 루프 세분 (기하 평활 없이 중점 삽입만)."""
    cache, new_V = {}, list(V)

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            cache[key] = len(new_V)
            new_V.append((V[a] + V[b]) / 2.0)
        return cache[key]

    new_F = []
    for a, b, c in F:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        new_F += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
    return np.asarray(new_V, dtype=np.float64), np.asarray(new_F, dtype=np.int32)


def make_blob(subdiv=4, seed=0, amp=0.35, n_bumps=7):
    """비대칭 혹이 있는 구형 메쉬. 대응 검증용.

    원통이나 구는 회전면이라 표면 위 미끄러짐에 아무 비용이 없어서
    대응의 의미적 정확성을 검증할 수 없다 (표면오차 0인데 엉뚱한 지점).
    무작위 위치의 가우시안 혹을 얹어 회전/평행 대칭을 깨면
    미끄러짐이 형상 불일치로 드러나 ARAP 이 실제로 잡아준다.
    """
    V, F = make_icosphere(subdiv)
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_bumps, 3))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    widths = rng.uniform(0.25, 0.6, n_bumps)
    amps = rng.uniform(0.5, 1.0, n_bumps) * amp
    r = np.ones(len(V))
    for c, w, a in zip(centers, widths, amps):
        r += a * np.exp(-((1.0 - V @ c) / w) ** 2)
    return V * r[:, None], F


def bend(V, curvature=1.2, axis=2, bend_axis=0):
    """axis 방향 직선을 반지름 r=1/curvature 인 원호로 굽힌다.

    척추선의 호 길이를 보존하므로 국소 회전이 큰 진짜 굽힘이다.
    선형 정점 보간이 무너지는 대표 케이스 (사지 수축).

        theta = z / r
        new_x = r - (r - x) cos(theta)
        new_z =     (r - x) sin(theta)
    """
    V = V.copy()
    r = 1.0 / curvature
    x, z = V[:, bend_axis].copy(), V[:, axis].copy()
    theta = z / r
    V[:, bend_axis] = r - (r - x) * np.cos(theta)
    V[:, axis] = (r - x) * np.sin(theta)
    return V


def make_cylinder(n_theta=32, n_z=24, radius=0.25, height=2.0):
    """뚜껑 없는 원통. 굽힘 테스트용 (팔다리 대용)."""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(-height / 2, height / 2, n_z)
    V = np.array([[radius * np.cos(t), radius * np.sin(t), z]
                  for z in zs for t in th], dtype=np.float64)
    F = []
    for i in range(n_z - 1):
        for j in range(n_theta):
            a = i * n_theta + j
            b = i * n_theta + (j + 1) % n_theta
            F += [[a, b, a + n_theta], [b, b + n_theta, a + n_theta]]
    return V, np.asarray(F, dtype=np.int32)


def twist(V, angle_per_unit=2.0, axis=2):
    """axis를 중심으로 높이에 비례해 비트는 변형. 큰 각도 회전 테스트용."""
    V = V.copy()
    ax = [0, 1, 2]
    ax.remove(axis)
    i, j = ax
    th = angle_per_unit * V[:, axis]
    ci, si = np.cos(th), np.sin(th)
    vi, vj = V[:, i].copy(), V[:, j].copy()
    V[:, i] = ci * vi - si * vj
    V[:, j] = si * vi + ci * vj
    return V