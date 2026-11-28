# -*- coding: utf-8 -*-
"""ДЗ: шаблон. Заполните TODO; команды и контракт — в README.md."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
        raise ValueError('Нужно не менее четырёх точек формата Nx2')
    if not np.isfinite(points).all():
        raise ValueError('Координаты точек должны быть конечными')
    center = points.mean(axis=0)
    mean_distance = np.linalg.norm(points - center, axis=1).mean()
    if mean_distance <= np.finfo(np.float64).eps:
        raise ValueError('Нельзя нормализовать совпадающие точки')
    scale = np.sqrt(2.0) / mean_distance
    T = np.array([[scale, 0., -scale * center[0]],
                  [0., scale, -scale * center[1]],
                  [0., 0., 1.]], dtype=np.float64)
    return project(points, T), T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2:
        raise ValueError('src и dst должны иметь одинаковую форму Nx2')
    if len(src) < 4 or not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError('Нужно не менее четырёх конечных пар точек')
    src_n, T_src = normalize_points(src)
    dst_n, T_dst = normalize_points(dst)
    rows = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        rows.append([-x, -y, -1., 0., 0., 0., u*x, u*y, u])
        rows.append([0., 0., 0., -x, -y, -1., v*x, v*y, v])
    A = np.asarray(rows, dtype=np.float64)
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError('Соответствия вырождены: гомографию определить нельзя')
    _, _, vt = np.linalg.svd(A, full_matrices=True)
    H = np.linalg.inv(T_dst) @ vt[-1].reshape(3, 3) @ T_src
    if abs(H[2, 2]) <= np.finfo(np.float64).eps * np.linalg.norm(H):
        raise ValueError('Гомографию нельзя нормировать по H[2,2]')
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if (src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2
            or len(src) < 4 or not np.isfinite(src).all() or not np.isfinite(dst).all()):
        raise ValueError('Нужно не менее четырёх конечных пар точек одинаковой формы Nx2')
    if not np.isfinite(threshold) or threshold <= 0 or not isinstance(iterations, int) or iterations < 1:
        raise ValueError('threshold и iterations должны быть положительными')
    rng = np.random.default_rng(seed)
    best_H, best_mask, best_score = None, None, (-1, -np.inf)
    for _ in range(iterations):
        sample = rng.choice(len(src), 4, replace=False)
        try:
            candidate = dlt(src[sample], dst[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = np.linalg.norm(project(src, candidate) - dst, axis=1)
        mask = np.isfinite(errors) & (errors <= threshold)
        count = int(mask.sum())
        score = (count, -float(np.sum(errors[mask] ** 2)))
        if count >= 4 and score > best_score:
            best_H, best_mask, best_score = candidate, mask, score
    if best_H is None:
        raise ValueError('RANSAC не нашёл согласованную модель')

    # Переоцениваем H по всем найденным инлаерам и повторно уточняем их маску.
    for _ in range(3):
        refined = dlt(src[best_mask], dst[best_mask])
        errors = np.linalg.norm(project(src, refined) - dst, axis=1)
        updated = np.isfinite(errors) & (errors <= threshold)
        best_H = refined
        if updated.sum() < 4 or np.array_equal(updated, best_mask):
            break
        best_mask = updated
    return best_H, best_mask.astype(bool)


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    if detector == 'sift':
        extractor, norm = cv2.SIFT_create(nfeatures=2500), cv2.NORM_L2
    elif detector == 'orb':
        extractor, norm = cv2.ORB_create(nfeatures=3000), cv2.NORM_HAMMING
    else:
        raise ValueError("detector должен быть 'sift' или 'orb'")
    if not np.isfinite(ratio) or not 0 < ratio < 1:
        raise ValueError('ratio должен быть между 0 и 1')
    keypoints1, descriptors1 = extractor.detectAndCompute(image1, None)
    keypoints2, descriptors2 = extractor.detectAndCompute(image2, None)
    if descriptors1 is None or descriptors2 is None or len(descriptors1) < 2 or len(descriptors2) < 2:
        raise ValueError('Недостаточно признаков для сопоставления')
    pairs = cv2.BFMatcher(norm, crossCheck=False).knnMatch(descriptors1, descriptors2, k=2)
    good = [pair[0] for pair in pairs
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    if len(good) < 4:
        raise ValueError('После ratio test осталось меньше четырёх соответствий')
    points1 = np.float64([keypoints1[m.queryIdx].pt for m in good])
    points2 = np.float64([keypoints2[m.trainIdx].pt for m in good])
    return points1, points2


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    if not images or len(images) != len(transforms):
        raise ValueError('Нужны непустые списки изображений и гомографий одинаковой длины')
    arrays = [np.asarray(image) for image in images]
    first = arrays[0]
    if (first.ndim not in (2, 3) or any(image.shape != first.shape for image in arrays)
            or any(image.dtype != np.uint8 for image in arrays)):
        raise ValueError('Все кадры должны быть одинакового размера и типа uint8')
    height, width = first.shape[:2]
    edge_corners = np.float64([[0, 0], [width, 0], [width, height], [0, height]])
    corners_all = []
    matrices = []
    for H in transforms:
        H = np.asarray(H, dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
            raise ValueError('Каждая гомография должна быть конечной и обратимой')
        warped_corners = project(edge_corners, H)
        if not np.isfinite(warped_corners).all():
            raise ValueError('Гомография переносит угол в бесконечность')
        corners_all.append(warped_corners)
        matrices.append(H)
    corners_all = np.concatenate(corners_all)
    left, top = np.floor(corners_all.min(axis=0)).astype(int)
    right, bottom = np.ceil(corners_all.max(axis=0)).astype(int)
    out_w, out_h = int(right - left), int(bottom - top)
    if out_w <= 0 or out_h <= 0:
        raise ValueError('Получился пустой панорамный холст')
    shift = np.array([[1., 0., -left], [0., 1., -top], [0., 0., 1.]])
    channels = 1 if first.ndim == 2 else first.shape[2]
    accum = np.zeros((out_h, out_w, channels), dtype=np.float64)
    weights = np.zeros((out_h, out_w), dtype=np.float64)
    for image, H in zip(arrays, matrices):
        transform = shift @ H
        source_mask = np.ones((height, width), dtype=np.uint8) * 255
        coverage = cv2.warpPerspective(source_mask, transform, (out_w, out_h),
                                       flags=cv2.INTER_NEAREST) > 0
        padded = np.pad(source_mask, 1, mode='constant')
        source_weight = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        warped_weight = cv2.warpPerspective(source_weight, transform, (out_w, out_h),
                                             flags=cv2.INTER_LINEAR)
        warped = cv2.warpPerspective(image, transform, (out_w, out_h),
                                     flags=cv2.INTER_LINEAR).astype(np.float64)
        weight = warped_weight * coverage
        if image.ndim == 2:
            warped = warped[..., None]
        accum += warped * weight[..., None]
        weights += weight
    blended = np.zeros_like(accum)
    np.divide(accum, weights[..., None], out=blended, where=weights[..., None] > 0)
    result = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    if first.ndim == 2:
        result = result[..., 0]
    return result, shift


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    current = np.asarray(current, dtype=np.float64)
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if current.shape != (3, 3) or not np.isfinite(current).all() or len(corners) < 4:
        raise ValueError('Нужны конечная H 3x3 и не менее четырёх углов')
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('alpha должен быть в диапазоне [0,1]')
    if previous is None or alpha == 1:
        return current / current[2, 2]
    previous = np.asarray(previous, dtype=np.float64)
    if previous.shape != (3, 3) or not np.isfinite(previous).all():
        raise ValueError('Предыдущая гомография должна быть конечной матрицей 3x3')
    old_projection = project(corners, previous)
    new_projection = project(corners, current)
    if not np.isfinite(old_projection).all() or not np.isfinite(new_projection).all():
        raise ValueError('Проекции углов должны быть конечными')
    smoothed = (1. - alpha) * old_projection + alpha * new_projection
    return dlt(corners, smoothed)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    frame, texture = np.asarray(frame), np.asarray(texture)
    H = np.asarray(H, dtype=np.float64)
    if (frame.ndim not in (2, 3) or texture.ndim != frame.ndim
            or frame.ndim == 3 and texture.shape[2] != frame.shape[2]
            or frame.dtype != np.uint8 or texture.dtype != np.uint8):
        raise ValueError('Кадр и текстура должны быть совместимыми изображениями uint8')
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        raise ValueError('H должна быть конечной обратимой матрицей 3x3')
    if not np.isfinite(opacity) or not 0 <= opacity <= 1:
        raise ValueError('opacity должен быть в диапазоне [0,1]')
    out_h, out_w = frame.shape[:2]
    tex_h, tex_w = texture.shape[:2]
    warped = cv2.warpPerspective(texture, H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    source_mask = np.full((tex_h, tex_w), 255, np.uint8)
    warped_mask = cv2.warpPerspective(source_mask, H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    alpha = (warped_mask.astype(np.float32) / 255.) * float(opacity)
    if frame.ndim == 3:
        alpha = alpha[..., None]
    blended = frame.astype(np.float32) * (1. - alpha) + warped.astype(np.float32) * alpha
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def stitch(images, detector='sift', ratio=0.75, seed=0):
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    panorama, _ = feather_blend(images, transforms)
    return panorama, reports


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4, display=False):
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                a, b = match_points(reference, frame, detector)
                H, _ = ransac_homography(a, b, iterations=150)
                previous = smooth_homography(previous, H, image_corners(reference), alpha)
                # Текстура масштабируется в размер опорного изображения.
                tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
                frame = overlay(frame, tex, previous)
                tracked += 1
            except ValueError:
                previous = None  # При потере цели старую H не рисуем.
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    return dict(frames=count, tracked=tracked, fps=count / elapsed)


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, alpha=args.alpha, display=args.display)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
