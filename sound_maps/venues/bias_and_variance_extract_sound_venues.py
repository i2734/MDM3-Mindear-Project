"""Place simulated phones in the venue and sample sound levels at their locations."""

import numpy as np


# Phone measurement error added to the simulated readings (phone_error argument below).
#   perfect     - no error: phones read the true level
#   real_phones - each simulated phone gets one fixed offset, picked at random from the
#                 mean errors of the six phones in the calibration experiment
#                 (calibration/SoundTracker_Calibration_Kit/03_Analysis/Summary_By_Phone.csv:
#                 IP01-IP04, SA01, SA02), plus random noise of SD 3.2 dB on every reading
#                 (the average per-phone SD in the same file)
#   real_calibrated - real_phones after calibration: each phone's own offset (as measured
#                 in the calibration experiment) is subtracted before the readings are used,
#                 leaving only the 3.2 dB noise. The offsets and noise are drawn exactly as for
#                 real_phones, so with the same seed the noise is identical and the two
#                 settings can be compared directly.
#   pooled      - the group's pooled error model from the updated calibration analysis
#                 (Overall_Error_Parameters): every reading -12.8096 dB plus noise of
#                 SD 10.9314 dB, i.e. the spread between phones is treated as random noise
#   legacy      - the earlier setting: every reading -2.5914 dB plus noise of SD 1.8874 dB
PHONE_ERROR = {
    "perfect": None,
    "real_phones": {"phone_offsets_db": [-13.93, -9.92, -11.05, -12.57, -32.44, 3.05],
                    "noise_sd_db": 3.2},
    "real_calibrated": {"phone_offsets_db": [-13.93, -9.92, -11.05, -12.57, -32.44, 3.05],
                        "noise_sd_db": 3.2, "calibrated": True},
    "pooled": {"phone_offsets_db": [-12.8096], "noise_sd_db": 10.9314},
    "legacy": {"phone_offsets_db": [-2.5914], "noise_sd_db": 1.8874},
}


def add_phone_error(measured, rng, error):
    """Add measurement error to the true levels at the phones, measured shape (T, N).

    Each phone gets a fixed offset (the same at every time step) plus random noise
    that changes every reading.
    """
    if error is None:
        return measured
    T, N = measured.shape
    choices = error["phone_offsets_db"]
    if len(choices) == 1:
        offsets = np.full(N, choices[0])                          # same offset for every phone
    else:
        offsets = rng.choice(choices, size=N)                     # one fixed offset per phone
    noise = rng.normal(0.0, error["noise_sd_db"], size=(T, N))    # new noise every reading
    if error.get("calibrated"):
        offsets = np.zeros(N)                                     # each phone's offset corrected
    return measured + offsets[None, :] + noise


def _validate(x, y, allowed_mask):
    """Find the grid coordinates where phones are allowed to be placed."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # if no audience mask is given, allow phones anywhere on the grid
    mask = np.ones((len(y), len(x)), bool) if allowed_mask is None else np.asarray(allowed_mask, dtype=bool)

    # get the coordinates of all the positions where phones can be placed
    X, Y = np.meshgrid(x, y)
    candidates = np.column_stack((X[mask], Y[mask]))

    return x, y, mask, candidates


def _spread_select(points, n):
    """Pick n points by repeatedly choosing the one furthest from any already picked."""
    # start with the point closest to the centre
    chosen = np.empty(n, dtype=int)
    chosen[0] = np.argmin(np.sum((points - points.mean(axis=0))**2, axis=1))

    nearest = np.sum((points - points[chosen[0]])**2, axis=1)
    nearest[chosen[0]] = -1

    # keep choosing the point furthest from its nearest selected phone
    for i in range(1, n):
        chosen[i] = np.argmax(nearest)
        new = np.sum((points - points[chosen[i]])**2, axis=1)
        nearest = np.minimum(nearest, new)
        nearest[chosen[:i + 1]] = -1

    return points[chosen]


def generate_phone_positions(x, y, n_phones, layout, seed=42, allowed_mask=None):
    """Choose n phone locations using random, clustered or roughly even grid spacing."""
    x, y, mask, candidates = _validate(x, y, allowed_mask)
    rng = np.random.default_rng(seed)

    # random phone positions across the audience area
    if layout == "random":
        indices = rng.choice(len(candidates), n_phones, replace=False)
        return candidates[indices]

    # clustered phone positions
    if layout == "clustered":

        # randomly choose a centre, then place phones more closely around it
        centre = candidates[rng.integers(len(candidates))]

        # scale the cluster size to 10% of the venue width and height
        scales = np.maximum([np.ptp(x) / 10, np.ptp(y) / 10], 1e-12)

        # add Gumbel noise so phones are randomly selected, with positions
        # closer to the cluster centre more likely to be chosen
        # uses "Stochastic Beams and Where to Find Them:
        # The Gumbel-Top-k Trick for Sampling Sequences Without Replacement"
        score = -0.5 * np.sum(((candidates - centre) / scales)**2, axis=1) + rng.gumbel(size=len(candidates))
        indices = np.argpartition(score, -n_phones)[-n_phones:]

        return candidates[indices]

    if layout == "grid":

        # Find the part of the audience area with mirror symmetry.
        core = mask & mask[::-1, :] & mask[:, ::-1] & mask[::-1, ::-1]
        jj, ii = np.where(mask)
        rectangular = mask[jj.min():jj.max()+1, ii.min():ii.max()+1].all()

        if not rectangular and core.sum() >= 0.95 * mask.sum():
            from scipy.spatial import cKDTree

            limit = int(3 * np.sqrt(n_phones / mask.mean())) + 5

            # Generate centred, regularly spaced rows or columns.
            def axis_options(axis):
                length = len(axis)
                options = []
                for count in range(2, min(length, limit) + 1):
                    if count % 2 and length % 2 == 0:
                        continue
                    for margin in np.linspace(0.25, 1.25, 21):
                        step = (length - 1) / (count - 1 + 2 * margin)
                        half = np.rint(step * (margin + np.arange(count // 2))).astype(int)
                        middle = np.array([length // 2] if count % 2 else [], dtype=int)
                        idx = np.r_[half, middle, length - 1 - half[::-1]]
                        if len(np.unique(idx)) == count:
                            options.append((idx, step, abs(margin - 0.5)))

                # Each row marks the grid cells used by one axis option.
                indices, steps, margins = zip(*options)
                A = np.zeros((len(options), length), dtype=np.float32)
                for i, idx in enumerate(indices):
                    A[i, idx] = 1
                return indices, np.array(steps), np.array(margins), A

            xs, dx, mx, A = axis_options(x)
            ys, dy, my, B = axis_options(y)
            stepx, stepy = np.median(np.diff(x)), np.median(np.diff(y))

            # Count valid phones for every combination of rows and columns.
            counts = A @ mask.T.astype(np.float32) @ B.T
            mirrored = A @ core.T.astype(np.float32) @ B.T
            i, j = np.where((counts == n_phones) & (mirrored == n_phones))

            # Prefer similar horizontal and vertical spacing.
            spacing = np.abs(np.log(dx[i] * stepx / (dy[j] * stepy)))
            ranking = spacing + 0.5 * (mx[i] + my[j])
            sample = candidates[np.linspace(0, len(candidates) - 1,
                                min(2048, len(candidates)), dtype=int)]
            area_per_phone = mask.sum() * abs(stepx * stepy) / n_phones

            best, best_score = None, np.inf
            seen = set()

            # Compare up to 64 distinct grids by nearest-phone distance.
            for k in np.argsort(ranking, kind="stable"):
                ix, iy = xs[i[k]], ys[j[k]]
                key = (tuple(ix), tuple(iy))
                if key in seen:
                    continue
                seen.add(key)

                xx, yy = np.meshgrid(x[ix], y[iy])
                valid = mask[np.ix_(iy, ix)]
                points = np.column_stack((xx[valid], yy[valid]))
                distances = cKDTree(points).query(sample)[0]
                score = np.mean(distances**2) / area_per_phone + 0.02 * spacing[k]

                if score < best_score:
                    best, best_score = points, score
                if len(seen) == 64:
                    break

            if best is not None:
                return best

        # Retain the original grid search for other geometries or if no
        # complete symmetric lattice with the exact count can be found.

        xmin, xmax = x[0], x[-1]
        ymin, ymax = y[0], y[-1]
        best = None
        best_score = float("inf")

        # estimate the required grid size and double it to account for the irregular audience area
        max_side = min(max(len(x), len(y)), max(2, int(2 * np.sqrt(n_phones / mask.mean()))))
        minimum = 2 if n_phones >= 4 else 1

        for rows in range(minimum, max_side + 1):
            for cols in range(minimum, max_side + 1):

                if rows * cols < n_phones:
                    continue

                # equally spaced points across the full venue
                gx = np.linspace(xmin, xmax, cols + 2)[1:-1]
                gy = np.linspace(ymin, ymax, rows + 2)[1:-1]
                # Snap each axis once, then form the Cartesian grid.
                ix_axis = np.abs(x[None, :] - gx[:, None]).argmin(axis=1)
                iy_axis = np.abs(y[None, :] - gy[:, None]).argmin(axis=1)
                ix, iy = np.meshgrid(ix_axis, iy_axis)
                ix, iy = ix.ravel(), iy.ravel()

                # remove points outside the audience area and any duplicates
                keep = mask[iy, ix]
                flat = np.unique(iy[keep] * len(x) + ix[keep])

                if len(flat) < n_phones:
                    continue

                points = np.column_stack((x[flat % len(x)], y[flat // len(x)]))

                dx = (xmax - xmin) / (cols + 1)
                dy = (ymax - ymin) / (rows + 1)

                # prefer similar spacing in both directions and fewer extra points
                spacing_penalty = abs(np.log(max(dx, 1e-12) / max(dy, 1e-12)))
                # penalise grids with extra points and unequal spacing, with a weighting of 0.5 for the spacing penalty
                score = len(points) - n_phones + 0.5 * spacing_penalty

                if score < best_score:
                    best_score = score
                    best = points

        # if there are extra grid points, keep the most spread out ones
        if best is None:
            return _spread_select(candidates, n_phones)

        if len(best) == n_phones:
            return best

        return _spread_select(best, n_phones)


def extract_measurements(sound_maps, x, y, phone_positions, allowed_mask=None):
    """Read each phone's sound level from the nearest map cell, for every time frame."""
    x, y, mask, _ = _validate(x, y, allowed_mask)
    maps = np.asarray(sound_maps, dtype=float)

    # add a time dimension if there is only one sound map
    if maps.ndim == 2:
        maps = maps[None, :, :]

    pos = np.asarray(phone_positions, dtype=float)

    # find the nearest sound map grid point to each phone
    ix = np.abs(x[None, :] - pos[:, 0, None]).argmin(axis=1)
    iy = np.abs(y[None, :] - pos[:, 1, None]).argmin(axis=1)

    # extract the sound level at each phone for every time frame
    return maps[:, iy, ix]


def prepare_interpolation_data(sound_maps, x, y, phone_counts, layouts, seed=42, allowed_mask=None,
                               phone_error="real_phones"):   
    """Build phone measurements and full-map true values for each layout and phone count.

    phone_error: a key of PHONE_ERROR at the top ("perfect", "real_phones", "real_calibrated", "pooled" or "legacy").
    """
    x, y, mask, _ = _validate(x, y, allowed_mask)    
    maps = np.asarray(sound_maps, dtype=float)

    if maps.ndim == 2:
        maps = maps[None, :, :]

    # all the audience positions where we want to estimate sound levels
    X, Y = np.meshgrid(x, y)
    query = np.column_stack((X[mask], Y[mask]))

    # actual simulated sound levels used to compare with interpolation predictions
    truth = maps[:, mask]

    result = {}

    # generate each phone layout and extract its measurements
    for layout in layouts:
        for n in phone_counts:
            positions = generate_phone_positions(x, y, n, layout, seed, mask)
            measured = extract_measurements(maps, x, y, positions, mask)

            rng = np.random.default_rng(seed + n + sum(map(ord, layout)))
            # add phone measurement error (see PHONE_ERROR at the top)
            measured = add_phone_error(measured, rng, PHONE_ERROR[phone_error])
            # Find the grid indices occupied by microphones
            ix = np.abs(x[None, :] - positions[:, 0, None]).argmin(axis=1)
            iy = np.abs(y[None, :] - positions[:, 1, None]).argmin(axis=1)

            training_flat = iy * len(x) + ix

            # Identify query locations that are NOT microphone positions
            query_flat = np.flatnonzero(mask.ravel())
            evaluation_mask = ~np.isin(query_flat, training_flat)

            result[(n, layout)] = {
                "phone_positions": positions,
                "phone_levels": measured,
                "query_positions": query,
                "true_levels": truth,
                "evaluation_mask": evaluation_mask
                    }

    return result
