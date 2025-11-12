import numpy as np
#############################################################################################################
#functions find bouts

def find_bouts(signal, value):
    idx = np.where(signal == value)[0]
    if len(idx) == 0:
        return [], []
    starts = [idx[0]]
    ends = []
    for i in range(1, len(idx)):
        if idx[i] != idx[i-1] + 1:
            ends.append(idx[i-1])
            starts.append(idx[i])
    ends.append(idx[-1])
    return starts, ends

def find_valid_bout_indices(x, y, t, stim_fly, stim_value,
                             min_length=140, pre_frames=0):
    """
    Find start and end indices of bouts where stim_fly == stim_value,
    and the corresponding x, y chunks are valid:
    - At least `min_length` frames long
    - At least `min_valid_fraction` of the x and y values are not NaN
    - pre_frames is applied **after** filtering to adjust the returned start indices

    Parameters:
    - x, y: position arrays
    - t: time vector
    - stim_fly: stimulus signal
    - stim_value: value to match in stim_fly
    - min_length: minimum number of frames required (default=140)
    - min_valid_fraction: minimum fraction of non-NaN data (default=0.75)
    - pre_frames: number of frames to shift the returned start index earlier (default=0)

    Returns:
    - valid_starts: list of valid bout start indices (with pre_frames applied)
    - valid_ends: list of valid bout end indices (unchanged)
    """
    min_valid_fraction=0.75
    
    starts, ends = find_bouts(stim_fly, stim_value)

    valid_starts = []
    valid_ends = []

    for start, end in zip(starts, ends):
        idx_range = np.arange(start, end + 1)
        if len(idx_range) < min_length:
            continue

        x_chunk = x[idx_range]
        y_chunk = y[idx_range]

        valid_x = np.count_nonzero(~np.isnan(x_chunk))
        valid_y = np.count_nonzero(~np.isnan(y_chunk))
        total = len(idx_range)

        if (valid_x / total < min_valid_fraction) or (valid_y / total < min_valid_fraction):
            continue

        start_with_pre = max(start - pre_frames, 0)
        valid_starts.append(start_with_pre)
        valid_ends.append(end)

    return valid_starts, valid_ends

#############################################################################################################

def get_total_bouts(x, y, t, stim_fly, stim_value, min_length=140):

    pre_frames=0

    starts, ends = find_valid_bout_indices(
        x, y, t, stim_fly, stim_value,
        min_length=min_length,
        pre_frames=pre_frames
    )
    bout_count = len(starts)
    return bout_count

#############################################################################################################

def get_flies_that_walked(centroid_file, stim_info_file, time_reg):
    num_flies = 48

    valid_flies_id = []
    for fly in range(num_flies):
        x_fly = centroid_file[fly, 0, :]
        y_fly = centroid_file[fly, 1, :]
        stim_fly = stim_info_file[fly, :]

        count_bout1 = get_total_bouts(
            x_fly, y_fly, time_reg, stim_fly, stim_value=1)

        count_boutm1 = get_total_bouts(
            x_fly, y_fly, time_reg, stim_fly, stim_value=-1)

        if count_bout1>=25 and count_boutm1>=25:
            valid_flies_id.append(fly)

    return valid_flies_id

#############################################################################################################
#############################################################################################################
#############################################################################################################

def get_xy_per_bout(x, y, t, stim_fly, stim_value, min_length=140, pre_frames=0):

    starts, ends = find_valid_bout_indices(
        x, y, t, stim_fly, stim_value,
        min_length=min_length,
        pre_frames=pre_frames
    )

    x_bouts = []
    y_bouts = []
    bout_times = []

    for start, end in zip(starts, ends):
        idx = np.arange(start, end + 1)
        x_chunk = x[idx]
        y_chunk = y[idx]
        t_chunk = t[idx]

        x_bouts.append(x_chunk)
        y_bouts.append(y_chunk)
        bout_times.append(t_chunk)

    return x_bouts, y_bouts, bout_times

#############################################################################################################

def get_disp_per_bout(x, y, t, stim_fly, stim_value, pre_frames=0):
    
    min_valid_fraction = 0.75
    min_length = 140

    starts, ends = find_valid_bout_indices(
        x, y, t, stim_fly, stim_value,
        min_length=min_length,
        pre_frames=pre_frames
    )

    disp_bouts = []
    t_bouts = []
    ignored_count = 0

    for start, end in zip(starts, ends):
        idx = np.arange(start, end + 1)
        x_chunk = x[idx]
        y_chunk = y[idx]
        t_chunk = t[idx]

        # Skip if any NaNs or if time trace is too short
        if len(t_chunk) < 2 or np.any(np.isnan(x_chunk)) or np.any(np.isnan(y_chunk)):
            ignored_count += 1
            continue

        dx = x_chunk[-1] - x_chunk[0]
        dy = y_chunk[-1] - y_chunk[0]
        displacement = np.sqrt(dx**2 + dy**2)

        disp_bouts.append(displacement)
        t_bouts.append(t_chunk)

    return disp_bouts, t_bouts, ignored_count

#############################################################################################################

def get_distance_per_bout(x, y, t, stim_fly, stim_value, pre_frames=0):
    """
    Compute distance traveled for each valid bout (ignoring those with NaNs).

    Parameters:
    - x, y, t: position and time arrays
    - stim_fly: stimulus array
    - stim_value: stimulus value to match (e.g., 1, -1, 0)
    - pre_frames: number of frames to include before each bout

    Returns:
    - distances: list of total distances (one per bout)
    - t_bouts: list of time arrays (one per bout)
    - ignored_count: number of bouts skipped due to NaNs or short length
    """

    min_valid_fraction = 0.75
    min_length = 140

    starts, ends = find_valid_bout_indices(
        x, y, t, stim_fly, stim_value,
        min_length=min_length,
        pre_frames=pre_frames
    )

    distances = []
    t_bouts = []
    ignored_count = 0

    for start, end in zip(starts, ends):
        idx = np.arange(start, end + 1)
        x_chunk = x[idx]
        y_chunk = y[idx]
        t_chunk = t[idx]

        # Skip if any NaNs or if time trace is too short
        if len(t_chunk) < 2 or np.any(np.isnan(x_chunk)) or np.any(np.isnan(y_chunk)):
            ignored_count += 1
            continue

        # Compute pairwise distance and sum total distance
        dx = np.diff(x_chunk)
        dy = np.diff(y_chunk)
        dist = np.sum(np.sqrt(dx**2 + dy**2))

        distances.append(dist)
        t_bouts.append(t_chunk)

    return distances, t_bouts, ignored_count

#############################################################################################################

def get_tortuosity_per_bout(x, y, t, stim_fly, stim_value, pre_frames=0):
    """
    Compute tortuosity for each valid bout (ignoring those with NaNs).

    Parameters:
    - x, y, t: position and time arrays
    - stim_fly: stimulus array
    - stim_value: stimulus value to match (e.g., 1, -1, 0)
    - pre_frames: number of frames to include before each bout

    Returns:
    - tortuosities: list of tortuosity values (one per bout)
    - t_bouts: list of time arrays (one per bout)
    - ignored_count: number of bouts skipped due to NaNs or short length
    """

    min_valid_fraction = 0.75
    min_length = 140

    starts, ends = find_valid_bout_indices(
        x, y, t, stim_fly, stim_value,
        min_length=min_length,
        pre_frames=pre_frames
    )

    tortuosities = []
    t_bouts = []
    ignored_count = 0

    for start, end in zip(starts, ends):
        idx = np.arange(start, end + 1)
        x_chunk = x[idx]
        y_chunk = y[idx]
        t_chunk = t[idx]

        # Skip if too short or contains NaNs
        if len(t_chunk) < 2 or np.any(np.isnan(x_chunk)) or np.any(np.isnan(y_chunk)):
            ignored_count += 1
            continue

        # Actual path length
        dx = np.diff(x_chunk)
        dy = np.diff(y_chunk)
        path_length = np.sum(np.sqrt(dx**2 + dy**2))

        # Straight-line distance
        straight_distance = np.sqrt((x_chunk[-1] - x_chunk[0])**2 + (y_chunk[-1] - y_chunk[0])**2)

        if straight_distance == 0:
            ignored_count += 1
            continue

        tortuosity = path_length / straight_distance
        tortuosities.append(tortuosity)
        t_bouts.append(t_chunk)

    return tortuosities, t_bouts, ignored_count

#############################################################################################################

def get_ang_vel_per_bout(x, y, t, stim_fly, stim_value, pre_frames=0):
    """
    Compute angular velocity traces for each valid bout (ignoring those with NaNs).

    Parameters:
    - x, y, t: position and time arrays
    - stim_fly: stimulus array
    - stim_value: stimulus value to match
    - min_length: minimum number of frames per bout
    - pre_frames: number of frames to include before each bout

    Returns:
    - ang_vel_bouts: list of angular velocity arrays (one per bout)
    - t_bouts: list of time arrays (one per bout)
    - ignored_count: number of bouts skipped due to NaNs or short length
    """
    
    min_valid_fraction = 0.75
    min_length=140

    starts, ends = find_valid_bout_indices(
        x, y, t, stim_fly, stim_value,
        min_length=min_length,
        pre_frames=pre_frames
    )

    ang_vel_bouts = []
    t_bouts = []
    ignored_count = 0

    for start, end in zip(starts, ends):
        idx = np.arange(start, end + 1)
        x_chunk = x[idx]
        y_chunk = y[idx]
        t_chunk = t[idx]

        # Skip if any NaNs or if time trace is too short
        if len(t_chunk) < 2 or np.any(np.isnan(x_chunk)) or np.any(np.isnan(y_chunk)):
            ignored_count += 1
            continue

        ang_vel = compute_angular_velocity(x_chunk, y_chunk, t_chunk)
        ang_vel_bouts.append(ang_vel)
        t_bouts.append(t_chunk)

    return ang_vel_bouts, t_bouts, ignored_count

#############################################################################################################

def get_ang_vel_per_bout2(x, y, t, stim_fly, stim_value, pre_frames=0):
    """
    Compute angular velocity traces for each valid bout (ignoring those with NaNs).

    Parameters:
    - x, y, t: position and time arrays
    - stim_fly: stimulus array
    - stim_value: stimulus value to match
    - min_length: minimum number of frames per bout
    - pre_frames: number of frames to include before each bout

    Returns:
    - ang_vel_bouts: list of angular velocity arrays (one per bout)
    - t_bouts: list of time arrays (one per bout)
    - ignored_count: number of bouts skipped due to NaNs or short length
    """
    
    min_valid_fraction = 0.75
    min_length=140

    starts, ends = find_valid_bout_indices(
        x, y, t, stim_fly, stim_value,
        min_length=min_length,
        pre_frames=pre_frames
    )

    ang_vel_bouts = []
    t_bouts = []
    ignored_count = 0

    for start, end in zip(starts, ends):
        idx = np.arange(start, end + 1)
        x_chunk = x[idx]
        y_chunk = y[idx]
        t_chunk = t[idx]

        # Skip if any NaNs or if time trace is too short
        if len(t_chunk) < 2 or np.any(np.isnan(x_chunk)) or np.any(np.isnan(y_chunk)):
            ignored_count += 1
            continue

        ang_vel = compute_angular_velocity(x_chunk, y_chunk, t_chunk)
        ang_vel_bouts.append(np.nanmean(ang_vel))
        t_bouts.append(t_chunk)

    return ang_vel_bouts, t_bouts, ignored_count

#############################################################################################################

def compute_angular_velocity(x, y, t):
    x = interpolate_nans(x)
    y = interpolate_nans(y)
    t = interpolate_nans(t)  # just in case

    dx = np.gradient(x, t)
    dy = np.gradient(y, t)
    heading = np.arctan2(dy, dx)
    heading_unwrapped = np.unwrap(heading)
    ang_vel_rad = np.gradient(heading_unwrapped, t)
    return np.rad2deg(ang_vel_rad)

def interpolate_nans(arr):
    """
    Linearly interpolate over NaNs in a 1D array.
    NaNs at the edges will remain NaN.
    """
    nans = np.isnan(arr)
    if np.all(nans):
        return arr  # all NaNs, leave as-is
    x = np.arange(len(arr))
    arr[nans] = np.interp(x[nans], x[~nans], arr[~nans])
    return arr