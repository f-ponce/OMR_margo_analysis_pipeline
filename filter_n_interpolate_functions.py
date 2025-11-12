import warnings
import time
import h5py
import numpy as np 
from scipy.interpolate import interp1d
from scipy import interpolate
from scipy.signal import savgol_filter

#filtering functions

#Kalman Filter Function
def KF( Y, Q, R, x1, P1, dt ):
    #Initialization
    F = np.array([[1, 0, dt, 0, 0.5*dt**2, 0], 
         [0, 1, 0, dt, 0, 0.5*dt**2],
         [0, 0, 1, 0, dt, 0],
         [0, 0, 0, 1, 0, dt],
         [0, 0, 0, 0, 1, 0],
         [0, 0, 0, 0, 0, 1]])
    
    lx = len(Q)
    
    H1 = np.zeros((2, 2))
    np.fill_diagonal(H1, 1)
    H2 = np.zeros((2, 4))
    H = np.concatenate([H1,H2],axis = 1)
    
    N = len(Y[1,:])
    
    x = x1
    
    P = P1
    
    #Create matrices to save x_min, p_min, x_plus and p_plus.
    x_min = np.zeros((lx,N))
    p_min = np.zeros((lx,lx,N))
    x_plus = np.zeros((lx,N))
    p_plus = np.zeros((lx,lx,N))
    
    #Forward Kalman Filter step.
    for i in range(N):
        x = F.dot(x)
    
        P = (F.dot(P)).dot(np.transpose(F))+Q
    
        x_min[:,i] = x
    
        p_min[:,:,i] = P

        k1 = P.dot(np.transpose(H))
        k2 = (H.dot(P)).dot(np.transpose(H))+R
        K = np.transpose(np.linalg.solve(np.transpose(k2),np.transpose(k1)))
    
        x = x + K.dot(Y[:,i] - (H.dot(x)))
    
        lx_1 = np.zeros((lx,lx))
        np.fill_diagonal(lx_1, 1)
        P = (lx_1-K.dot(H)).dot(P)
    
        x_plus[:,i] = x
        p_plus[:,:,i] = P

    #Backward Rauch-Tung-Striebel smoother step.
    xs = np.zeros((lx,N))
    Ps = np.zeros((lx,lx,N))

    for k in range(N)[::-1]:
        if k+1 == N:
            xs[:,k] = x_plus[:,k]
            Ps[:,:,k] = p_plus[:,:,k]
        
        else:
            a1 = p_plus[:,:,k].dot(np.transpose(F))
            a2 = p_min[:,:,k+1]
            A = np.transpose(np.linalg.solve(np.transpose(a2),np.transpose(a1)))
        
            xs[:,k] = x_plus[:,k] + A.dot(xs[:,k+1]-x_min[:,k+1])
            
            Ps[:,:,k] = p_plus[:,:,k] + A.dot(Ps[:,:,k+1] - p_min[:,:,k+1]).dot(np.transpose(A))
    
    return xs, Ps

def get_xy_smooth( Y, dt, Q_vec ):
    Q = np.array([[Q_vec[0], 0, 0, 0, 0, 0], 
              [0, Q_vec[1], 0, 0, 0, 0],
              [0, 0, Q_vec[2], 0, 0, 0],
              [0, 0, 0, Q_vec[3], 0, 0],
              [0, 0, 0, 0, Q_vec[4], 0],
              [0, 0, 0, 0, 0, Q_vec[5]]])
    R = np.zeros((2, 2))
    np.fill_diagonal(R, 1)

    P1 = np.zeros((6, 6))
    np.fill_diagonal(P1, 1)

    #x1 = np.squeeze([np.zeros((2,1)), np.zeros((2,1)), np.zeros((2,1))])
    x1 = np.zeros((1,6))
    x1 = x1[0]
    # Run KF for first time:

    xs1, Ps1 = KF( Y, Q, R, x1, P1, dt )

    x1 = xs1[:,0]

    P1 = Ps1[:,:,0]

    xs2, Ps2 = KF( Y, Q, R, x1, P1, dt )
    
    X_smooth = np.zeros((6,len(Y[1,:])))
    X_smooth[0:2,:] = xs2[0:2,:]
    X_smooth[2:4,:] = xs2[2:4,:]
    X_smooth[4:6,:] = xs2[4:6,:]
    
    return X_smooth

#process trajectories functions 

def find_glitch_jumps(t, x, y, glitch_distance_thresh):
    """
    Find frames where the jump is so big it's clearly a glitch.

    Parameters:
    - glitch_distance_thresh: units (pixels) for major glitches (e.g., 50 units)
    
    Returns:
    - jump_indices: array of frames where major glitches happen
    """

    dx = np.diff(x)
    dy = np.diff(y)
    dist = np.sqrt(dx**2 + dy**2)

    # Very large jumps only
    jump_idx = np.where(dist > glitch_distance_thresh)[0]
    return jump_idx

def fill_remaining_nans(t, data):
    """
    Safely fill NaNs in data by linear interpolation.
    If all data are NaN, returns the original array.
    """
    data = np.asarray(data)
    t = np.asarray(t)

    isnan = np.isnan(data)

    if np.all(isnan):
        # All values are NaN → Cannot fill → Return as is
        print("Warning: All data are NaN. Returning original array without filling.")
        return data.copy()

    if not np.any(isnan):
        # No NaNs → Nothing to fill
        return data.copy()

    # Normal interpolation
    data_filled = data.copy()
    data_filled[isnan] = np.interp(t[isnan], t[~isnan], data[~isnan])

    return data_filled

def clean_and_kalman_smooth_final(t, x, y, Q_vec, glitch_distance_thresh=10, min_chunk_length=3):
    """
    Mask glitches -> Fill small gaps -> Kalman filter clean chunks.
    """

    t = np.asarray(t)
    x = np.asarray(x)
    y = np.asarray(y)

    x_masked = x.copy()
    y_masked = y.copy()

    # Find jumps
    dx = np.diff(x)
    dy = np.diff(y)
    dist = np.sqrt(dx**2 + dy**2)

    glitch_idx = np.where(dist > glitch_distance_thresh)[0]

    # Mask glitches
    for idx in glitch_idx:
        if idx+1 < len(x_masked):
            x_masked[idx+1] = np.nan
            y_masked[idx+1] = np.nan

    x_kalman_full = np.full_like(x, np.nan)
    y_kalman_full = np.full_like(y, np.nan)

    # Find good chunks (continuous non-NaN)
    not_nan = ~np.isnan(x_masked) & ~np.isnan(y_masked)
    valid_idx = np.where(not_nan)[0]

    if len(valid_idx) == 0:
        return x_kalman_full, y_kalman_full

    chunk_starts = [valid_idx[0]]
    chunk_ends = []

    for i in range(1, len(valid_idx)):
        if valid_idx[i] != valid_idx[i-1] + 1:
            chunk_ends.append(valid_idx[i-1])
            chunk_starts.append(valid_idx[i])
    chunk_ends.append(valid_idx[-1])

    for start, end in zip(chunk_starts, chunk_ends):
        if end - start + 1 < min_chunk_length:
            continue

        idx = np.arange(start, end+1)
        t_chunk = t[idx]
        x_chunk = x_masked[idx]
        y_chunk = y_masked[idx]

        dt = np.median(np.diff(t_chunk))
        Y = np.vstack((x_chunk, y_chunk))

        X_smooth = get_xy_smooth(Y, dt, Q_vec)

        x_kalman_full[idx] = X_smooth[0, :]
        y_kalman_full[idx] = X_smooth[1, :]

    return x_kalman_full, y_kalman_full

# dt_est = np.median(np.diff(t))
# a = 10
# #Q_vec = [a, a, a/dt_est, a/dt_est, a/dt_est**2, a/dt_est**2]
# Q_vec = [1.5, 1.5, 1, 1, 0.5, 0.5]
        
# x_kalman, y_kalman = clean_and_kalman_smooth_final(
#             t, x, y,
#             Q_vec,
#             glitch_distance_thresh=30,  # Only split if the jump is really huge
#             min_chunk_length=3         # Only smooth decent sized chunks
# )

def clean_and_savgol_smooth(t, x, y, window_length=11, polyorder=2, glitch_distance_thresh=10, min_chunk_length=5):
    """
    Clean and smooth fly trajectory using Savitzky-Golay filter:
    - Detect and mask large jumps
    - Smooth only continuous motion
    """

    t = np.asarray(t)
    x = np.asarray(x)
    y = np.asarray(y)

    x_masked = x.copy()
    y_masked = y.copy()

    # Find big jumps
    dx = np.diff(x)
    dy = np.diff(y)
    dist = np.sqrt(dx**2 + dy**2)

    glitch_idx = np.where(dist > glitch_distance_thresh)[0]

    # Mask glitch frames
    for idx in glitch_idx:
        if idx + 1 < len(x_masked):
            x_masked[idx+1] = np.nan
            y_masked[idx+1] = np.nan

    x_smooth_full = np.full_like(x, np.nan)
    y_smooth_full = np.full_like(y, np.nan)

    # Find good chunks (continuous non-NaN)
    not_nan = ~np.isnan(x_masked) & ~np.isnan(y_masked)
    valid_idx = np.where(not_nan)[0]

    if len(valid_idx) == 0:
        return x_smooth_full, y_smooth_full

    chunk_starts = [valid_idx[0]]
    chunk_ends = []

    for i in range(1, len(valid_idx)):
        if valid_idx[i] != valid_idx[i-1] + 1:
            chunk_ends.append(valid_idx[i-1])
            chunk_starts.append(valid_idx[i])
    chunk_ends.append(valid_idx[-1])

    for start, end in zip(chunk_starts, chunk_ends):
        if end - start + 1 < min_chunk_length:
            continue

        idx = np.arange(start, end+1)
        t_chunk = t[idx]
        x_chunk = x_masked[idx]
        y_chunk = y_masked[idx]

        # Fill small gaps (already none here, but safe)
        x_chunk_filled = fill_remaining_nans(t_chunk, x_chunk)
        y_chunk_filled = fill_remaining_nans(t_chunk, y_chunk)

        # Apply Savitzky-Golay filter
        if len(x_chunk_filled) < window_length:
            continue  # Need enough points for SG filter

        x_smooth = savgol_filter(x_chunk_filled, window_length=window_length, polyorder=polyorder)
        y_smooth = savgol_filter(y_chunk_filled, window_length=window_length, polyorder=polyorder)

        x_smooth_full[idx] = x_smooth
        y_smooth_full[idx] = y_smooth

    return x_smooth_full, y_smooth_full

def interpolate_valid_chunks(t, x, y, num_points=216000):
    """
    Interpolate only across valid (non-NaN) chunks of data.
    Avoids interpolating across gaps (glitches).
    
    Parameters:
    - t: original time array
    - x, y: position arrays with possible NaNs
    - num_points: number of points in the output uniform grid

    Returns:
    - t_eq: uniform time array
    - x_eq, y_eq: interpolated position arrays
    """

    # Create uniform time grid
    t_eq = np.linspace(t[0], t[-1], num_points)

    # Initialize interpolated arrays with NaNs
    x_eq = np.full_like(t_eq, np.nan)
    y_eq = np.full_like(t_eq, np.nan)

    # Find valid (non-NaN) points
    valid_idx = np.where(~np.isnan(x) & ~np.isnan(y))[0]

    if len(valid_idx) == 0:
        return t_eq, x_eq, y_eq

    # Find continuous chunks
    chunk_starts = [valid_idx[0]]
    chunk_ends = []

    for i in range(1, len(valid_idx)):
        if valid_idx[i] != valid_idx[i-1] + 1:
            chunk_ends.append(valid_idx[i-1])
            chunk_starts.append(valid_idx[i])
    chunk_ends.append(valid_idx[-1])

    # Interpolate chunk by chunk
    for start, end in zip(chunk_starts, chunk_ends):
        idx = np.arange(start, end+1)
        t_chunk = t[idx]
        x_chunk = x[idx]
        y_chunk = y[idx]

        if len(t_chunk) < 2:
            continue  # Skip too small chunks

        # Find where uniform time overlaps with this chunk
        mask_eq = (t_eq >= t_chunk[0]) & (t_eq <= t_chunk[-1])

        # Interpolate inside chunk
        x_eq[mask_eq] = np.interp(t_eq[mask_eq], t_chunk, x_chunk)
        y_eq[mask_eq] = np.interp(t_eq[mask_eq], t_chunk, y_chunk)

    return t_eq, x_eq, y_eq

def interpolate_valid_chunks_1d(t, x, num_points=216000):
    """
    Interpolate only across valid (non-NaN) chunks of a 1D data array.
    Avoids interpolating across gaps (glitches).

    Parameters:
    - t: original time array
    - x: 1D position array with possible NaNs
    - num_points: number of points in the output uniform grid

    Returns:
    - t_eq: uniform time array
    - x_eq: interpolated position array
    """

    t = np.asarray(t)
    x = np.asarray(x)

    # Create uniform time grid
    t_eq = np.linspace(t[0], t[-1], num_points)

    # Initialize interpolated array with NaNs
    x_eq = np.full_like(t_eq, np.nan)

    # Find valid (non-NaN) points
    valid_idx = np.where(~np.isnan(x))[0]

    if len(valid_idx) == 0:
        return t_eq, x_eq

    # Find continuous chunks
    chunk_starts = [valid_idx[0]]
    chunk_ends = []

    for i in range(1, len(valid_idx)):
        if valid_idx[i] != valid_idx[i-1] + 1:
            chunk_ends.append(valid_idx[i-1])
            chunk_starts.append(valid_idx[i])
    chunk_ends.append(valid_idx[-1])

    # Interpolate chunk by chunk
    for start, end in zip(chunk_starts, chunk_ends):
        idx = np.arange(start, end+1)
        t_chunk = t[idx]
        x_chunk = x[idx]

        if len(t_chunk) < 2:
            continue  # Skip too small chunks

        # Find where uniform time overlaps with this chunk
        mask_eq = (t_eq >= t_chunk[0]) & (t_eq <= t_chunk[-1])

        # Interpolate inside chunk
        x_eq[mask_eq] = np.interp(t_eq[mask_eq], t_chunk, x_chunk)

    return t_eq, x_eq