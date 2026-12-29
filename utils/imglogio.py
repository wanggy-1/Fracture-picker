"""
Image log input/output functions.
"""

import sys, math, random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize
from scipy.stats import circmean
from scipy.interpolate import NearestNDInterpolator
from PIL import Image
from skimage import exposure
from skimage.filters import sato, hessian


def read_csv(fpath: str, 
             azimuth_col: bool = True, 
             vlim: tuple = (None, None)):
	"""
	Read image log data from a CSV file.

	Args:
		fpath (str): File path.
		azimuth_col (bool): Whether the column name contains azimuth.
							Defaults to True.
		vlim (tuple): Clip log values, in the format of (min, max).
					  Defaults to (None, None), which is not to clip the log values.
		
	Returns:
		value (numpy.ndarray): Log value.
		z (numpy.ndarray): Measured depth.
		phi (numpy.ndarray): Azimuth.
		units (dict): {'z': Measured depth unit, 
					   'value': Logging value unit}.
	"""
	# Load data.
	df = pd.read_csv(fpath, skipinitialspace=True, dtype=object)

	# Get azimuthal angles.
	if azimuth_col:
		phi = df.columns[1:]
		phi = np.array(phi, dtype=np.float64)
	else:
		n_phi = len(df.columns) - 1
		phi = np.linspace(0, 360, n_phi, endpoint=False)

	# Get tool depths.
	z = df.values[1:, 0].astype(np.float64)

	# Get log values.
	value = df.values[1:, 1:].astype(np.float64)

	# Clip log values if needed.
	vmin, vmax = vlim
	if vmin != None or vmax != None:
		value = np.clip(value, a_min=vmin, a_max=vmax)

	# Get units.
	units = {}
	units['z'] = df.values[0, 0]
	units['value'] = df.values[0, 1]

	return value, z, phi, units


def write_csv(fpath: str, 
              value: np.ndarray, 
              z: np.ndarray, 
              phi: np.ndarray, 
              unitV: str, 
              unitZ: str):
    """
    Write image log data into a file in .csv format.

    Args:
        fpath (str): Output file path.
        value (np.ndarray): Log value.
        z (numpy.ndarray): Measured depth.
        phi (numpy.ndarray): Azimuth.
        unitV (str): Unit of log value.
        unitZ (str): Unit of measured depth.
    """
    # Column names.
    colName = ['Depth']
    
    # The first row contains units of measured depth and log value.
    unitRow = [unitZ]
    
    # Add new elements to column names and the unit row.
    for x in phi:
        colName.append(str(x))
        unitRow.append(unitV)
    
    # Create a dataframe of unit row.
    df0 = pd.DataFrame(data=[unitRow], columns=colName)
    
    # Create a dataframe of measured depth and log value.
    df1 = pd.DataFrame(data=np.c_[z, value], columns=colName)
    
    # Concatenate the two dataframes.
    df = pd.concat([df0, df1], ignore_index=True)
    
    # Write dataframe to file path.
    df.to_csv(fpath, index=False)
    
    
def read_npz(path):
    """
    Return:
        xzip (dict):
        1. xzip["data"]: image log
        2. xzip["depth"]: measured depths
        3. xzip["azimuth"]: azimuth
        4. xzip["data_unit"]: unit of the image log
        5. xzip["depth_unit"]: unit of the measured depth
    """
    with np.load(path, allow_pickle=True) as z:
        xzip = {k: z[k] for k in z.files}
    return xzip


def write_npz(path: str, data: dict):
    np.savez_compressed(path, **data)
    
    
def crop_img_log(logval: np.ndarray, 
                 z: np.ndarray, 
                 nh: int = None, 
                 nw: int = None, 
                 verbose: bool = False):
    """
    Crop image log in measured depth direction.

    Args:
        logval (numpy.ndarray): Log value.
        z (numpy.ndarray): Measured depth.  
        nh (int | optional): Desired image log height (in sample numbers) after cropping.
                             If None, then it will be the height of the original image log. 
                             Defaults to None.
        nw (int | optional): Desired image log width (in sample numbers) after cropping.
                             If None, then it will be the width of the original image log. 
                             Defaults to None.
        verbose (bool): Whether to print the processing progress on screen.
                        Defaults to False. 

    Returns:
        output (list[dict]): The cropped image log.
                             {'value': log value, 'z': measured depth}. 
    """       
    # Initialize output.
    output = []
    
    # Get log length.
    log_h = logval.shape[0]
    log_w = logval.shape[1]
    
    # Output shape.
    if nh is None:
        nh = log_h
    if nw is None:
        nw = log_w
        
    # Crop image log.
    if verbose:
        sys.stdout.write('\rCropping image log...')
    i = 0
    stop = 0
    while(stop == 0):
        top = i * nh  # Top indice.
        bot = (i + 1) * nh  # Bottom indice.
        if bot >= log_h:
            bot = log_h
            stop = 1
        crop_logval = logval[top:bot, :]  # Cropped image log.
        crop_z = z[top:bot]  # Cropped measured depth.
        if log_w != nw:
            crop_logval = resize(crop_logval, (len(crop_logval), nw))
        output.append({'value': crop_logval, 'z': crop_z})
        i += 1
    
    if verbose:
        sys.stdout.write(' Done.\n')

    return output


def minmax_scale(x):
    """
    Scale data range to 0 and 1 by its minimum and maximum values.
    The data distribution will not be changed.

    Args:
        x (Numpy.ndarray): Input data.

    Returns:
        y (Numpy.ndarray): Scaled data.
    """
    min = np.nanmin(x)
    max = np.nanmax(x)
    y = (x - min) / (max - min)
    
    return y


def histeq_scale(x: np.ndarray):
    """
    Scale data range to 0 and 1 using histogram equalization.

    Args:
        x (numpy.ndarray): Input data.
    
    Returns:
        y (numpy.ndarray): Scaled data.
    """
    condition = np.invert(np.isnan(x))
    y = np.full(x.shape, fill_value=np.nan)
    y[condition] = exposure.equalize_hist(x[condition])
    
    return y


def interp_nn(z, v, zi):
	"""
	Interpolate image log to new measured depths
	using nearest-neighbor interpolation.

	Args:
		z (numpy.ndarray): Original measured depth.
		v (numpy.ndarray): Image log
		zi (numpy.ndarray): New measured depth.
	"""
	# Initialize the interpolated log values.
	vi = np.zeros((len(zi), v.shape[-1]), dtype=v.dtype)

	# Infer sampling spacing from original measured depth.
	dzs = np.diff(z)

	# In case that the sampling spacing is not uniform, 
	# take its maxima.
	dz = np.amax(dzs)

	# Interpolation.
	for i in range(len(zi)):
		sys.stdout.write("\rInterpolating: %.2f%%" % 
						 ((i + 1) / len(zi) * 100))
		# Find the nearest neighbor of new measured depth 
		# in a depth interval equivalent to the sampling
		# spacing of original measured depth.
		
		# Depth interval.
		c = (z > zi[i] - dz / 2) & (z <= zi[i] + dz / 2)
		
		# Original measured depth in the interval.
		zit = z[c]

		# Original log values in the interval. 
		vit = v[c, :]

		# The nearest neighbor to the new measured depth.
		ind = np.argmin(np.abs(zit - zi[i]))

		# Take its log value.
		vi[i, :] = vit[ind, :]

	sys.stdout.write("\n")

	return vi


def split_consecutive(x: np.ndarray):
	"""
 	Split consecutive numbers.

	Args:
		x (np.ndarray): _description_

	Returns:
		_type_: _description_
	"""
	y = np.split(x, np.where(np.diff(x)!=1)[0]+1)

	return y


def loop_consecutive(x: list[np.ndarray], end_num: int, tolerence: int = 0):
    """
    Loop consecutive numbers.
    For examples:
    ************************************
    if
    x = [array[0, 1, 2], array[4, 5, 6], array[8, 9, 10]], 
    end_num = 10, 
    tolerence = 0
    then the output
    y = [array[4, 5, 6], array[8, 9, 10, 0, 1, 2]]
    ************************************
    if
    x = [array[1, 2], array[4, 5, 6], array[8, 9]], 
    end_num = 10, 
    tolerence = 1
    then the output
    y = [array[4, 5, 6], array[8, 9, 1, 2]]
    ************************************ 
    if
    x = [array[0, 1, 2], array[4, 5, 6], array[8, 9]], 
    end_num = 10, 
    tolerence = 1
    then the output
    y = [array[4, 5, 6], array[8, 9, 0, 1, 2]]
    ************************************ 
    if
    x = [array[1, 2], array[4, 5, 6], array[8, 9, 10]], 
    end_num = 10, 
    tolerence = 1
    then the output
    y = [array[4, 5, 6], array[8, 9, 10, 1, 2]]
    """
    m = end_num + 1
    n = len(x)

    # 1) Build a forward‐edge map: edge[i] == True if x[i] connects to x[i+1 mod n]
    edge = [False] * n
    for i in range(n):
        a, b = x[i], x[(i+1) % n]
        gap = (int(b[0]) - int(a[-1]) - 1) % m
        edge[i] = (gap <= tolerence)

    # 2) Find connected components in the ring graph
    visited = [False] * n
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        comp = []
        while stack:
            u = stack.pop()
            if visited[u]:
                continue
            visited[u] = True
            comp.append(u)
            # predecessor
            p = (u - 1) % n
            if edge[p] and not visited[p]:
                stack.append(p)
            # successor
            if edge[u] and not visited[(u + 1) % n]:
                stack.append((u + 1) % n)
        clusters.append(comp)

    # 3) For each cluster, concatenate in the correct order
    results = []
    for comp in clusters:
        if len(comp) == 1:
            # lone segment
            results.append(x[comp[0]])
        else:
            # find the start of the chain (one without an incoming edge)
            start = next(
                (u for u in comp if not (edge[(u-1) % n] and ((u-1) % n) in comp)),
                comp[0]
            )
            seq = []
            u = start
            for _ in range(len(comp)):
                seq.append(x[u])
                nxt = (u + 1) % n
                if edge[u] and nxt in comp:
                    u = nxt
                else:
                    break
            results.append(np.concatenate(seq))

    # 4) Sort by first element so that isolated segments come in ascending order
    results.sort(key=lambda arr: int(arr[0]))
    return results


def resample(z, v, dz, method='average', verbose=True):
    """
    Resample image log.

    Args:
        z (Numpy.ndarray): Measured depth.
        v (Numpy.ndarray): Log value. Must be 2d array.
        dz (Float): Depth spacing after resampling.
        method (String): Resampling method. 
                         Options are:
                         1 - 'nearest': Take the nearest neighbor as the resampled value.
                         2 - 'average': Take the mean value in [z-dz/2, z+dz/2] as the resampled value.
                         3 - 'median': Take the median value in [z-dz/2, z+dz/2] as the resampled value.
                         4 - 'rms': Take the root-mean-squre value in [z-dz/2, z+dz/2] as the resampled value.
                         5 - 'circmean': Take the circular mean value in [z-dz/2, z+dz/2] as the resampled value.
                         Defaults to 'average'.

    Returns:
        znew (Numpy.ndarray): Resampled measured depth.
        vnew (Numpy.ndarray): Resampled log value.
    """
    # New Measured depth after resampling.
    znew = np.arange(start=np.amin(z) // dz * dz, 
                     stop=np.amax(z) // dz * dz + 2 * dz, 
                     step=dz, 
                     dtype=np.float64)
    
    # Initialize a new log value array, filled with NaNs.
    vnew = np.full((len(znew), v.shape[-1]), fill_value=np.nan, dtype=np.float64)
    
    # Resampling.
    for i in range(len(znew)):
        if verbose:
            sys.stdout.write('\rResampling: %.2f%%' % ((i+1) / len(znew) * 100))
        condition = (z > znew[i] - dz / 2) & (z <= znew[i] + dz / 2)  # Depth interval.
        index = np.argwhere(condition)  # Array-index in the depth interval.
        v_tmp = v[index]  # Logging value in the depth interval.
        z_tmp = z[index]  # Measured depth value in the depth interval.
        if len(v_tmp):  # If the depth interval contains log values.
            if method == 'nearest':  # Take the nearest neighbor.
                index_nn = np.argmin(np.abs(z_tmp - znew[i]))  # Array index of the nearest neighbor.
                vnew[i, :] = v_tmp[index_nn, :]
            if method == 'average':  # Take the average value.
                vnew[i, :] = np.nanmean(v_tmp, axis=0)
            if method == 'median':  # Take the median value.
                vnew[i, :] = np.nanmedian(v_tmp, axis=0)
            if method == 'rms':  # Take the root-mean-square value.
                vnew[i, :] = np.sqrt(np.nanmean(v_tmp**2, axis=0))
            if method == 'circmean':  # Take the circular mean value.
                v_tmp = np.deg2rad(v_tmp)
                vnew[i, :] = circmean(v_tmp, axis=0, high=math.pi, 
                                      nan_policy='omit')
                vnew[i, :] = np.rad2deg(vnew[i, :])
    if verbose:
        sys.stdout.write('\n')
    
    # Remove missing values.
    df = pd.DataFrame(data=np.c_[znew, vnew])
    # df.dropna(axis='index', how='any', inplace=True)
    # df.reset_index(drop=True, inplace=True)
    
    znew, vnew = df.values[:, 0], df.values[:, 1:] 
    
    return znew, vnew


def angle360(theta):
    """
    Convert the angle from [-180, 180] degree to [0, 360) degree. The y-axis points north.
    :param theta: (numpy.ndarray, integer or float) - The angle ([-180, 180] degree) with respect to x-axis,
                                                      a.k.a. the four-quadrant angle.
    :return: phi: (numpy.ndarray, integer or float) - The angle ([0, 360) degree) with respect to north,
                                                      rotating clockwise.
    """
    if isinstance(theta, np.ndarray):
        phi = np.zeros(theta.shape, dtype=np.float64)
        if (theta < -180).any() | (theta > 180).any():
            c = (theta < -180) | (theta > 180)
            raise ValueError('The angle (theta) must be -180<=theta<=180. Get these values instead:', theta[c])
        else:
            c1 = (theta >= -180) & (theta <= 90)
            c2 = (theta > 90) & (theta <= 180)
            phi[c1] = 90 - theta[c1]
            phi[c2] = 450 - theta[c2]
    else:
        if -180 <= theta <= 90:
            phi = 90 - theta
        elif 90 < theta <= 180:
            phi = 450 - theta
        else:
            raise ValueError('The angle (theta) must be -180<=theta<=180. Get %.2f instead.' % theta)
    return phi


def loop360(x):
	"""
	Loop the azimuth angle less than 0 or greater than 360.
	For example, azimuth angle -30 degree will be 330 degree, 
	and azimuth angle 390 degree will be 30 degree.

	Arg:
	x (numpy.ndarray or float): Azimuth angle [degree].

	Return:
	y (numpy.ndarray or float): Azimuth angle in [0, 360) degree. 
	"""
	if isinstance(x, np.ndarray):
		y = x.copy()
		y[y >= 360] = y[y >= 360] % 360
		y[y < 0] = y[y < 0] % 360
	else:
		y = x
		y = y % 360

	return y


def loop180(x: float|np.ndarray):
	"""
	Loop the azimuth angle less than 0 or greater than 180.
	For example, azimuth angle -30 degree will be 150 degree, 
	and azimuth angle 210 will be 30 degree.

	Arg:
	x (float or np.ndarray): Azimuth angle [degree].

	Return:
	y (float or np.ndarray): Azimuth angle in [0, 180) degree.
	"""
	if isinstance(x, np.ndarray):
		y = x.copy()
		y[y >= 180] = y[y >= 180] % 180
		y[y < 0] = y[y < 0] % 180
	else:
		y = x
		y = y % 180
	
	return y


def fill_nan(data):
    """
    Fill NaN values in a image log using the nearest neighbor interpolation.
    """
    # A boolean array indicating normal values (True) and NaN values (False).
    mask = ~np.isnan(data)
    # Coordinates of the array.
    xx, yy = np.meshgrid(np.arange(data.shape[1]), np.arange(data.shape[0]))
    # Coordinates of normal values.
    xy = np.c_[xx[mask].ravel(), yy[mask].ravel()]
    # Interpolation.
    interp = NearestNDInterpolator(xy, data[mask].ravel())
    data_itp = interp(xx.ravel(), yy.ravel()).reshape(data.shape)
    
    return data_itp


def normalize(x):
    x_mean = np.nanmean(x)
    x_std = np.nanstd(x)
    y = (x - x_mean) / x_std
    
    return y


def angular_diff(x1, x2):
    """
    Calculate angular/circular difference of two azimuths.
    """
    if x1 > 180:
        x1 -= 180
    if x2 > 180:
        x2 -= 180
    y = np.zeros(3, dtype=np.float32)
    y[0] = abs(x1 - x2)
    y[1] = abs(x1 + 180 - x2)
    y[2] = abs(x2 + 180 - x1)
    y = np.min(y)
    
    return y


def azimuth_diff(x1, x2):
    diff = abs(x1 - x2)
    if diff > 180:
        diff = 360 - diff
    
    return diff


def angle2azimuth(x):
	"""
	Convert the azimuthal angle clockwise from north direction (y-axis) ([0, 180] degree)
	to the counter-clockwise angle from x-axis ([0, 180] degree).

	Args:
		x (float or numpy.ndarray): Counter-clockwise angle from x-axis [0, 180].
	
	Returns:
		y (float or numpy.ndarray): Azimuthal angle clockwise from north direction [0, 180]. 
	"""
	if isinstance(x, np.ndarray):
		if (x > 180).any() or (x < 0).any():
			n = len(x[(x > 180) | (x < 0)])
			raise ValueError("The input angle array x must satisfy 0<=x<=180, "
							 "got %d elements out of range." % n)
		else:
			y = x.copy()
			y[(y >= 0) & (y <= 90)] = 90 - y[(y >= 0) & (y <= 90)]
			y[(y > 90) & (y <= 180)] = 270 - y[(y > 90) & (y <= 180)]
	
	else:
		if 0 <= x <= 90:
			y = 90 - x
		elif 90 < x <= 180:
			y = 270 - x
		else:
			raise ValueError("The input angle x must satisfy 0<=x<=180, got %.2f instead." % x)

	return y


def azimuth2angle(x):
	"""
	Convert the azimuthal angle clockwise from north direction (y-axis) ([0, 180] degree)
	to the counter-clockwise angle from x-axis ([0, 180] degree).

	Args:
		x (float or numpy.ndarray): Azimuthal angle clockwise from north direction [0, 180]. 

	Returns:
		y (float or numpy.ndarray): Counter-clockwise angle from x-axis [0, 180]. 
	"""
	if isinstance(x, np.ndarray):
		if (x > 180).any() or (x < 0).any():
			n = len(x[(x > 180) | (x < 0)])
			raise ValueError("The input angle array x must satisfy 0<=x<=180, "
							 "got %d elements out of range." % n)
		else:
			y = x.copy()
			y[(y >= 0) & (y <= 90)] = 90 - y[(y >= 0) & (y <= 90)]
			y[(y > 90) & (y <= 180)] = 270 - y[(y > 90) & (y <= 180)]
	
	else:
		if 0 <= x <= 90:
			y = 90 - x
		elif 90 < x <= 180:
			y = 270 - x
		else:
			raise ValueError("The input angle x must satisfy 0<=x<=180, got %.2f instead." % x)

	return y


def polar2cart(radius, angle):
	"""
	Convert polar coordinates to Cartesian coordinates.

	Args:
		radius (Numpy.ndarray): Radius
		angle (Numpy.ndarray): Azimuthal angle.

	Returns:
		x (Numpy.ndarray): X-coordinates.
		y (Numpy.ndarray): Y-coordinates.
	"""
	x = np.zeros(radius.shape, dtype=np.float64)
	y = np.zeros(radius.shape, dtype=np.float64)
	if radius.ndim == 2:
		for j in range(radius.shape[-1]):
			x[:, j] = radius[:, j] * math.sin(math.radians(angle[j]))
			y[:, j] = radius[:, j] * math.cos(math.radians(angle[j]))
	elif radius.ndim == 1:
		x = radius * np.sin(np.radians(angle))
		y = radius * np.cos(np.radians(angle))
	else:
		raise ValueError("Dimension of radius can only be 1 or 2, get %d instead" % radius.ndim)
	return x, y


def mse(x0, x1):
    """
    Compute mean squared error between x0 and x1.

    Args:
        x0 (Numpy.ndarray): Data array 0.
        x1 (Numpy.ndarray): Data array 1.

    Returns:
        y (Numpy.ndarray): Mean squared error between x0 and x1.
    """
    if x0.ndim > 1 or x1.ndim > 1:
        raise ValueError('The inputs must be 1d arrays.')
    y = (x0 - x1) ** 2
    
    return y


def plot_image_log(
    log, 
    cbar_label="Amplitude", 
    cmap="afmhot", 
    save_path="./amp.png", 
    vmin=None, 
    vmax=None, 
    use_clim=False, 
    use_extent=True, 
    hide_axis=False, 
    use_ax=None
):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    if use_clim:
        vmin, vmax = log['clim']
    if use_ax is None:
        plt.figure()
        if isinstance(log, dict):
            if use_extent:
                im = plt.imshow(log["data"], cmap=cmap, extent=[0, 360, log["depth"].max(), log["depth"].min()], aspect='auto', vmin=vmin, vmax=vmax)
                plt.xticks([0, 90, 180, 270, 360])
                plt.xlabel('Azimuth (°)')
                plt.ylabel('Depth (m)')
            else:
                im = plt.imshow(log["data"], cmap=cmap, vmin=vmin, vmax=vmax)
            divider = make_axes_locatable(plt.gca())
            cax = divider.append_axes('right', size='5%', pad=0.08) 
            cbar = plt.colorbar(im, cax=cax)
            if cbar_label is not None:
                cbar.ax.set_ylabel(f'{cbar_label} (%s)' % log["data_unit"])
        elif isinstance(log, np.ndarray):
            im = plt.imshow(log, cmap=cmap, vmin=vmin, vmax=vmax)
            divider = make_axes_locatable(plt.gca())
            cax = divider.append_axes('right', size='5%', pad=0.08) 
            cbar = plt.colorbar(im, cax=cax)
            if cbar_label is not None:
                cbar.ax.set_ylabel(f'{cbar_label}')
        else:
            raise ValueError("Unsupported variable type of 'log'.")
        if hide_axis:
            ax = plt.gca()
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    else:
        ax = use_ax
        if isinstance(log, dict):
            if use_extent:
                im = ax.imshow(log["data"], cmap=cmap, extent=[0, 360, log["depth"].max(), log["depth"].min()], aspect='auto', vmin=vmin, vmax=vmax)
                ax.set_xticks([0, 90, 180, 270, 360])
                ax.set_xlabel('Azimuth (°)')
                ax.set_ylabel('Depth (m)')
            else:
                im = ax.imshow(log["data"], cmap=cmap, vmin=vmin, vmax=vmax)
            divider = make_axes_locatable(ax)
            cax = divider.append_axes('right', size='5%', pad=0.08) 
            cbar = plt.colorbar(im, cax=cax)
            if cbar_label is not None:
                cbar.ax.set_ylabel(f'{cbar_label} (%s)' % log["data_unit"])
        elif isinstance(log, np.ndarray):
            im = ax.imshow(log, cmap=cmap, vmin=vmin, vmax=vmax)
            divider = make_axes_locatable(ax)
            cax = divider.append_axes('right', size='5%', pad=0.08) 
            cbar = plt.colorbar(im, cax=cax)
            if cbar_label is not None:
                cbar.ax.set_ylabel(f'{cbar_label}')
        if hide_axis:
            ax.axis("off")


def plot_fmi_log(log, cmap="afmhot_r", save_path="./log.png"):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    plt.figure()
    im = plt.imshow(log["data"], cmap=cmap, extent=[0, 360, log["depth"].max(), log["depth"].min()], aspect='auto')
    plt.xticks([0, 90, 180, 270, 360])
    plt.xlabel('Azimuth (°)')
    plt.ylabel('Depth (m)')
    divider = make_axes_locatable(plt.gca())
    cax = divider.append_axes('right', size='5%', pad=0.08) 
    cbar = plt.colorbar(im, cax=cax)
    cbar.ax.set_ylabel('Log value (%s)' % log["data_unit"])
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_image_log_mask(
    log, 
    mask, 
    cbar_label="Amplitude", 
    cmap="gray", 
    mask_color="red", 
    save_path="./amp_label.png", 
    vmin=None, 
    vmax=None, 
    use_clim=False, 
    use_ax=None
):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    if mask_color in ["red", "r"]:
        color = np.array([255/255, 0/255, 0/255, 0.3])
    elif mask_color in ["blue", "b"]:
        color = np.array([0/255, 0/255, 255/255, 0.3])
    elif mask_color in ["green", "g"]:
        color = np.array([0/255, 255/255, 0/255, 0.3])
    else:
        raise ValueError("Does not support the color %s, choose 'red', 'green', or 'blue'" % mask_color)
    mask_img = mask["data"].reshape(mask["data"].shape[0], mask["data"].shape[1], 1) * color.reshape(1, 1, -1)
    if use_clim:
        vmin, vmax = log["clim"]
    if use_ax is None:
        plt.figure()
        im = plt.imshow(log["data"], cmap=cmap, extent=[0, 360, log["depth"].max(), log["depth"].min()], aspect='auto', vmin=vmin, vmax=vmax)
        plt.imshow(mask_img, extent=[0, 360, mask["depth"].max(), mask["depth"].min()], aspect='auto')
        plt.xticks([0, 90, 180, 270, 360])
        plt.xlabel('Azimuth [°]')
        plt.ylabel('Depth [m]')
        divider = make_axes_locatable(plt.gca())
        cax = divider.append_axes('right', size='5%', pad=0.08) 
        cbar = plt.colorbar(im, cax=cax)
        cbar.ax.set_ylabel(f'{cbar_label} (%s)' % log["data_unit"])
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    else:
        ax = use_ax
        im = ax.imshow(log["data"], cmap=cmap, extent=[0, 360, log["depth"].max(), log["depth"].min()], aspect='auto', vmin=vmin, vmax=vmax)
        ax.imshow(mask_img, extent=[0, 360, mask["depth"].max(), mask["depth"].min()], aspect='auto')
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlabel('Azimuth [°]')
        ax.set_ylabel('Depth [m]')
        divider = make_axes_locatable(ax)
        cax = divider.append_axes('right', size='5%', pad=0.08) 
        cbar = plt.colorbar(im, cax=cax)
        cbar.ax.set_ylabel(f'{cbar_label} (%s)' % log["data_unit"])
        
        
def plot_image_log_mask_multiclass(
    log,
    mask, 
    class_names,
    colors,
    cmap="gray", 
    save_path="./amp_label.png",
    vmin=None,
    vmax=None,
    use_clim=False,
    use_ax=None,
    alpha=0.3
):
    """
    Example:
    
    class_names = [
            "BG",       # 0
            "NF",       # 1
            "DITF",     # 2
            "E-DITF",   # 3
            "Unknown",  # 4
        ]
        
    colors = np.array([
            [0, 0, 0],        # BG
            [255, 0, 0],      # NF
            [0, 255, 0],      # DITF
            [0, 0, 255],      # E-DITF
            [255, 255, 0],    # Unknown
        ])
    """
    import numpy as np
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    colors = np.asarray(colors, dtype=float)
    if colors.max() > 1.0:
        colors = colors / 255.0

    if len(class_names) != len(colors):
        raise ValueError("len(class_names) must equal len(colors).")

    if use_clim:
        vmin, vmax = log["clim"]

    mask_data = np.asarray(mask["data"]).astype(int)
    ncls = len(class_names)

    if mask_data.min() < 0 or mask_data.max() >= ncls:
        raise ValueError(
            f"mask labels out of range: got [{mask_data.min()}, {mask_data.max()}], "
            f"but valid class ids are 0 to {ncls - 1}."
        )

    # overlay RGBA: background transparent, others colored
    overlay = np.zeros(mask_data.shape + (4,), dtype=float)
    for cls_id in range(1, ncls):  # background stays transparent
        cls_mask = (mask_data == cls_id)
        overlay[cls_mask, :3] = colors[cls_id]
        overlay[cls_mask, 3] = alpha

    # colormap/norm for label colorbar
    cmap_label = ListedColormap(colors)
    bounds = np.arange(ncls + 1) - 0.5
    norm = BoundaryNorm(bounds, cmap_label.N)

    created_fig = False
    if use_ax is None:
        fig, ax = plt.subplots()
        created_fig = True
    else:
        ax = use_ax
        fig = ax.figure

    # base log image
    ax.imshow(
        log["data"],
        cmap=cmap,
        extent=[0, 360, log["depth"].max(), log["depth"].min()],
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
    )

    # overlay mask
    ax.imshow(
        overlay,
        extent=[0, 360, mask["depth"].max(), mask["depth"].min()],
        aspect="auto",
        interpolation="none",
    )

    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlabel("Azimuth [°]")
    ax.set_ylabel("Depth [m]")

    # only mask colorbar
    divider = make_axes_locatable(ax)
    cax_mask = divider.append_axes("right", size="5%", pad=0.08)
    sm = plt.cm.ScalarMappable(cmap=cmap_label, norm=norm)
    sm.set_array([])
    cbar_mask = plt.colorbar(sm, cax=cax_mask, boundaries=bounds)
    cbar_mask.set_ticks(np.arange(ncls))
    cbar_mask.set_ticklabels(class_names)
    cbar_mask.ax.tick_params(length=0)
    cbar_mask.ax.set_ylabel("Classes")

    if created_fig:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_mask(mask, 
              class_names,
              colors, 
              save_path="./amp_label.png",
              use_ax=None, 
              hide_axis=False, 
              cbar_label=None, 
              use_extent=True
              ):
    from matplotlib.colors import ListedColormap
    from matplotlib.colors import BoundaryNorm
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    
    colors = np.asarray(colors, dtype=float)
    if colors.max() > 1.0:
        colors = colors / 255.0

    if len(class_names) != len(colors):
        raise ValueError("len(class_names) must equal len(colors).")

    mask_data = np.asarray(mask["data"]).astype(int)
    ncls = len(class_names)

    if mask_data.min() < 0 or mask_data.max() >= ncls:
        raise ValueError(
            f"mask labels out of range: got [{mask_data.min()}, {mask_data.max()}], "
            f"but valid class ids are 0 to {ncls - 1}."
        )
    
    # colormap/norm for label colorbar
    cmap_label = ListedColormap(colors)
    bounds = np.arange(ncls + 1) - 0.5
    norm = BoundaryNorm(bounds, cmap_label.N)

    created_fig = False
    if use_ax is None:
        fig, ax = plt.subplots()
        created_fig = True
    else:
        ax = use_ax
        fig = ax.figure
        
    # Visualize mask.
    if hide_axis:
        ax.axis("off")
    if use_extent:
        im = ax.imshow(mask_data, cmap=cmap_label, norm=norm, interpolation="none", resample=False, 
                       extent=[0, 360, mask["depth"].max(), mask["depth"].min()], aspect="auto")
    else:
        im = ax.imshow(mask_data, cmap=cmap_label, norm=norm, interpolation="none", resample=False)
    ax.set_xlabel("Azimuth (°)")
    ax.set_ylabel(f"Depth ({mask['depth_unit']})")
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.08)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_ticks(np.arange(ncls))
    cbar.set_ticklabels(class_names)
    cbar.ax.tick_params(length=0)
    if cbar_label is not None:
        cbar.ax.set_ylabel(cbar_label)
    
    if created_fig:
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    

def plot_fmi_log_mask(log, mask, cmap="gray_r", 
                      mask_color=["black", "red"], 
                      mask_alpha=0.4, 
                      save_path="./log_label.png"):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    
    lut = np.stack([
            rgba(c, alpha=0.0 if i == 0 else mask_alpha)
            for i, c in enumerate(mask_color)
        ], axis=0)
    mask_img = lut[mask["data"]]

    plt.figure()
    im = plt.imshow(log["data"], cmap=cmap, extent=[0, 360, log["depth"].max(), log["depth"].min()], aspect='auto')
    plt.imshow(mask_img, extent=[0, 360, mask["depth"].max(), mask["depth"].min()], aspect='auto')
    plt.xticks([0, 90, 180, 270, 360])
    plt.xlabel('Azimuth [°]')
    plt.ylabel('Depth [m]')
    divider = make_axes_locatable(plt.gca())
    cax = divider.append_axes('right', size='5%', pad=0.08) 
    cbar = plt.colorbar(im, cax=cax)
    cbar.ax.set_ylabel('Log value (%s)' % log["data_unit"])
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_uint8_png_no_axes(img_uint8, path_png, path_npy=None):
    Image.fromarray(img_uint8.astype(np.uint8), mode="L").save(path_png)
    if path_npy is not None:
        np.save(path_npy, img_uint8.astype(np.uint8))


def rgba(name, alpha=0.3):
    import matplotlib.colors as mcolors
    r, g, b = mcolors.to_rgb(name)
    return np.array([r, g, b, alpha], float)


def agc_scale(x: np.ndarray, win: int = None, eps: float = 1e-8, k: float = 2.5):
    """
    Robust AGC (automatic gain control) for image logs.
    Local standardization in a sliding window along depth,
    with safeguards against low-variance and sparse-data windows.

    Returns scaled image in [0, 1].
    """

    x = x.astype(np.float32)

    # RGB case
    if x.ndim == 3:
        return np.stack([agc_scale(x[..., c], win=win, eps=eps, k=k) for c in range(x.shape[2])], axis=-1)

    H, W = x.shape

    # Auto window
    if win is None:
        win = int(0.5 * H)
    win = max(33, min(win, int(0.75 * H)))
    if win % 2 == 0:
        win += 1

    pad = win // 2

    # Valid mask
    valid = np.isfinite(x)

    # Replace invalid with 0
    x0 = np.where(valid, x, 0.0)

    # Pad
    x0p = np.pad(x0, ((pad, pad), (0, 0)), mode="edge")
    vp  = np.pad(valid.astype(np.float32), ((pad, pad), (0, 0)), mode="edge")

    # --- Sliding window sums (shape-safe) ---
    zero = np.zeros((1, W), dtype=np.float32)
    csum  = np.cumsum(np.vstack([zero, x0p]), axis=0)
    csum2 = np.cumsum(np.vstack([zero, x0p * x0p]), axis=0)
    ccnt  = np.cumsum(np.vstack([zero, vp]), axis=0)

    wsum  = csum[win:]  - csum[:-win]
    wsum2 = csum2[win:] - csum2[:-win]
    wcnt  = ccnt[win:]  - ccnt[:-win]

    # ---------- 关键稳定措施开始 ----------

    # 1) 有效样本比例阈值（防止缺测条纹）
    min_valid_ratio = 0.3
    bad = wcnt < (min_valid_ratio * win)

    # 避免除零
    wcnt = np.maximum(wcnt, 1.0)

    mean = wsum / wcnt
    var  = wsum2 / wcnt - mean * mean
    var  = np.maximum(var, 0.0)
    std  = np.sqrt(var + eps)

    # 2) 全局尺度底线（防止 std → 0）
    gstd = np.nanstd(x)
    std_floor = 0.05 * gstd
    std = np.maximum(std, std_floor)

    # Local z-score
    z = (x - mean) / std

    # 窗口太差的位置 → 不做强增强
    z[bad] = 0.0

    # ---------- 稳定措施结束 ----------

    # Dynamic range compression
    z = np.tanh(z / k)

    # Map to [0, 1]
    y = 0.5 * (z + 1.0)

    # Preserve invalid
    y[~valid] = np.nan
    return y


def _box_filter_nan_2d(x: np.ndarray, valid: np.ndarray, kh: int, kw: int, mode_w: str = "wrap"):
    """
    Fast 2D box filter with invalid-value support using integral image.

    Parameters
    ----------
    x : (H, W) float32
        Input array with invalid values already replaced by 0.
    valid : (H, W) bool
        Valid mask.
    kh, kw : int
        Window size along depth and azimuth.
    mode_w : str
        Padding mode along azimuth. "wrap" is recommended for image logs.

    Returns
    -------
    wsum : (H, W) float32
        Local sum in each window.
    wcnt : (H, W) float32
        Local valid count in each window.
    """
    H, W = x.shape
    ph = kh // 2
    pw = kw // 2

    x_pad = np.pad(x, ((ph, ph), (0, 0)), mode="edge")
    v_pad = np.pad(valid.astype(np.float32), ((ph, ph), (0, 0)), mode="edge")

    if mode_w == "wrap":
        x_pad = np.pad(x_pad, ((0, 0), (pw, pw)), mode="wrap")
        v_pad = np.pad(v_pad, ((0, 0), (pw, pw)), mode="wrap")
    else:
        x_pad = np.pad(x_pad, ((0, 0), (pw, pw)), mode="edge")
        v_pad = np.pad(v_pad, ((0, 0), (pw, pw)), mode="edge")

    Hp, Wp = x_pad.shape

    ix = np.zeros((Hp + 1, Wp + 1), dtype=np.float32)
    iv = np.zeros((Hp + 1, Wp + 1), dtype=np.float32)
    ix[1:, 1:] = np.cumsum(np.cumsum(x_pad, axis=0), axis=1)
    iv[1:, 1:] = np.cumsum(np.cumsum(v_pad, axis=0), axis=1)

    y0 = np.arange(0, H, dtype=np.int32)
    y1 = y0 + kh
    x0 = np.arange(0, W, dtype=np.int32)
    x1 = x0 + kw

    wsum = (
        ix[y1[:, None], x1[None, :]]
        - ix[y0[:, None], x1[None, :]]
        - ix[y1[:, None], x0[None, :]]
        + ix[y0[:, None], x0[None, :]]
    )
    wcnt = (
        iv[y1[:, None], x1[None, :]]
        - iv[y0[:, None], x1[None, :]]
        - iv[y1[:, None], x0[None, :]]
        + iv[y0[:, None], x0[None, :]]
    )

    return wsum.astype(np.float32), wcnt.astype(np.float32)


def _anisotropic_agc_core(
    x: np.ndarray,
    win_depth: int,
    win_azimuth: int,
    eps: float = 1e-8,
    k: float = 2.5,
    min_valid_ratio: float = 0.3,
    std_floor_ratio: float = 0.05,
    mode_w: str = "wrap",
):
    """
    Core anisotropic AGC on a single 2D image.

    Returns
    -------
    y : (H, W) float32
        Output in [0, 1].
    z : (H, W) float32
        Local normalized response before tanh compression.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got {x.shape}")

    H, W = x.shape
    win_depth = int(win_depth)
    win_azimuth = int(win_azimuth)

    win_depth = max(3, min(win_depth, H if H % 2 == 1 else H - 1))
    win_azimuth = max(3, min(win_azimuth, W if W % 2 == 1 else W - 1))

    if win_depth % 2 == 0:
        win_depth += 1
    if win_azimuth % 2 == 0:
        win_azimuth += 1

    valid = np.isfinite(x)
    x0 = np.where(valid, x, 0.0).astype(np.float32)

    wsum, wcnt = _box_filter_nan_2d(x0, valid, win_depth, win_azimuth, mode_w=mode_w)
    wsum2, _ = _box_filter_nan_2d(x0 * x0, valid, win_depth, win_azimuth, mode_w=mode_w)

    min_valid = min_valid_ratio * win_depth * win_azimuth
    bad = wcnt < min_valid

    wcnt_safe = np.maximum(wcnt, 1.0)
    mean = wsum / wcnt_safe
    var = wsum2 / wcnt_safe - mean * mean
    var = np.maximum(var, 0.0)
    std = np.sqrt(var + eps)

    gstd = np.nanstd(x)
    if not np.isfinite(gstd) or gstd < eps:
        gstd = 1.0
    std_floor = std_floor_ratio * gstd
    std = np.maximum(std, std_floor)

    z = (x - mean) / std
    z[bad] = 0.0

    zc = np.tanh(z / k)
    y = 0.5 * (zc + 1.0)
    y[~valid] = np.nan
    z[~valid] = np.nan
    return y.astype(np.float32), z.astype(np.float32)


def anisotropic_agc_scale(
    x: np.ndarray,
    win_depth: int = None,
    win_azimuth: int = 9,
    eps: float = 1e-8,
    k: float = 2.5,
    min_valid_ratio: float = 0.3,
    std_floor_ratio: float = 0.05,
    mode_w: str = "wrap",
):
    """
    Anisotropic 2D AGC for image logs.

    Compared with 1D depth-only AGC, this version computes local mean/std
    in a 2D anisotropic window (depth x azimuth), which is usually better
    at preserving vertical induced fractures while still enhancing weak
    natural fractures.

    Parameters
    ----------
    x : np.ndarray
        Input image, shape (H, W) or (H, W, C).
    win_depth : int or None
        Local window size along depth. If None, auto-set from H.
    win_azimuth : int
        Local window size along azimuth.
    eps : float
        Numerical epsilon.
    k : float
        Strength of tanh compression. Larger k => weaker compression.
    min_valid_ratio : float
        Minimum valid-sample ratio inside local window.
    std_floor_ratio : float
        Floor ratio of global std to avoid over-amplifying flat areas.
    mode_w : str
        Padding mode along azimuth. Use "wrap" for circular image logs.

    Returns
    -------
    y : np.ndarray
        AGC-scaled image in [0, 1], same shape as x.
    """
    x = x.astype(np.float32)

    if x.ndim == 3:
        return np.stack(
            [
                anisotropic_agc_scale(
                    x[..., c],
                    win_depth=win_depth,
                    win_azimuth=win_azimuth,
                    eps=eps,
                    k=k,
                    min_valid_ratio=min_valid_ratio,
                    std_floor_ratio=std_floor_ratio,
                    mode_w=mode_w,
                )
                for c in range(x.shape[2])
            ],
            axis=-1,
        )

    if x.ndim != 2:
        raise ValueError(f"x must be 2D or 3D, but got shape {x.shape}")

    H, W = x.shape

    if win_depth is None:
        win_depth = int(0.2 * H)

    win_depth = max(33, min(int(win_depth), max(33, int(0.75 * H))))
    if win_depth % 2 == 0:
        win_depth += 1

    win_azimuth = max(3, min(int(win_azimuth), W if W % 2 == 1 else W - 1))
    if win_azimuth % 2 == 0:
        win_azimuth += 1

    y, _ = _anisotropic_agc_core(
        x,
        win_depth=win_depth,
        win_azimuth=win_azimuth,
        eps=eps,
        k=k,
        min_valid_ratio=min_valid_ratio,
        std_floor_ratio=std_floor_ratio,
        mode_w=mode_w,
    )
    return y


def dual_scale_anisotropic_agc(
    x: np.ndarray,
    short_win_depth: int = 49,
    short_win_azimuth: int = 7,
    long_win_depth: int = 129,
    long_win_azimuth: int = 15,
    short_k: float = 2.2,
    long_k: float = 3.0,
    eps: float = 1e-8,
    min_valid_ratio: float = 0.3,
    std_floor_ratio: float = 0.05,
    mode_w: str = "wrap",
    fusion: str = "adaptive",
    alpha: float = 0.5,
    return_all: bool = False,
):
    """
    Dual-scale anisotropic AGC for image logs.

    Parameters
    ----------
    x : np.ndarray
        Input image, shape (H, W) or (H, W, C).
    short_win_depth, short_win_azimuth : int
        Window sizes for short-scale AGC. Better for weak natural fractures.
    long_win_depth, long_win_azimuth : int
        Window sizes for long-scale AGC. Better for long vertical induced fractures.
    short_k, long_k : float
        tanh compression strengths for short/long scales.
        Larger k => milder compression.
    eps : float
        Numerical epsilon.
    min_valid_ratio : float
        Minimum valid ratio required in local window.
    std_floor_ratio : float
        Floor ratio of global std to stabilize flat areas.
    mode_w : str
        Padding mode along azimuth. Use "wrap" for circular image logs.
    fusion : str
        "adaptive", "weighted", or "maxabs".
    alpha : float
        Weight of short-scale result when fusion="weighted":
            fused = alpha * short + (1 - alpha) * long
    return_all : bool
        If True, return dict with short/long/fused outputs and intermediate z maps.

    Returns
    -------
    fused : np.ndarray
        Final fused result in [0, 1], same shape as x.
    or
    out : dict
        If return_all=True, returns keys:
            "short", "long", "fused", "z_short", "z_long", "weight_short"
    """
    x = x.astype(np.float32)

    if x.ndim == 3:
        outputs = [
            dual_scale_anisotropic_agc(
                x[..., c],
                short_win_depth=short_win_depth,
                short_win_azimuth=short_win_azimuth,
                long_win_depth=long_win_depth,
                long_win_azimuth=long_win_azimuth,
                short_k=short_k,
                long_k=long_k,
                eps=eps,
                min_valid_ratio=min_valid_ratio,
                std_floor_ratio=std_floor_ratio,
                mode_w=mode_w,
                fusion=fusion,
                alpha=alpha,
                return_all=return_all,
            )
            for c in range(x.shape[2])
        ]

        if return_all:
            return {
                "short": np.stack([o["short"] for o in outputs], axis=-1),
                "long": np.stack([o["long"] for o in outputs], axis=-1),
                "fused": np.stack([o["fused"] for o in outputs], axis=-1),
                "z_short": np.stack([o["z_short"] for o in outputs], axis=-1),
                "z_long": np.stack([o["z_long"] for o in outputs], axis=-1),
                "weight_short": np.stack([o["weight_short"] for o in outputs], axis=-1),
            }
        return np.stack(outputs, axis=-1)

    if x.ndim != 2:
        raise ValueError(f"x must be 2D or 3D, got shape {x.shape}")

    y_short, z_short = _anisotropic_agc_core(
        x,
        win_depth=short_win_depth,
        win_azimuth=short_win_azimuth,
        eps=eps,
        k=short_k,
        min_valid_ratio=min_valid_ratio,
        std_floor_ratio=std_floor_ratio,
        mode_w=mode_w,
    )

    y_long, z_long = _anisotropic_agc_core(
        x,
        win_depth=long_win_depth,
        win_azimuth=long_win_azimuth,
        eps=eps,
        k=long_k,
        min_valid_ratio=min_valid_ratio,
        std_floor_ratio=std_floor_ratio,
        mode_w=mode_w,
    )

    valid = np.isfinite(x)
    fusion = fusion.lower()

    if fusion == "weighted":
        a = float(np.clip(alpha, 0.0, 1.0))
        fused = a * y_short + (1.0 - a) * y_long
        weight_short = np.full_like(y_short, a, dtype=np.float32)

    elif fusion == "maxabs":
        choose_short = np.abs(z_short) >= np.abs(z_long)
        fused = np.where(choose_short, y_short, y_long)
        weight_short = choose_short.astype(np.float32)

    elif fusion == "adaptive":
        s_abs = np.abs(z_short)
        l_abs = np.abs(z_long)
        denom = s_abs + l_abs + eps
        w_short = s_abs / denom
        w_short = 0.5 * w_short + 0.25
        w_short = np.clip(w_short, 0.2, 0.8).astype(np.float32)
        fused = w_short * y_short + (1.0 - w_short) * y_long
        weight_short = w_short

    else:
        raise ValueError("fusion must be one of {'adaptive', 'weighted', 'maxabs'}")

    fused[~valid] = np.nan
    weight_short[~valid] = np.nan

    if return_all:
        return {
            "short": y_short.astype(np.float32),
            "long": y_long.astype(np.float32),
            "fused": fused.astype(np.float32),
            "z_short": z_short.astype(np.float32),
            "z_long": z_long.astype(np.float32),
            "weight_short": weight_short.astype(np.float32),
        }

    return fused.astype(np.float32)


def rm_neg_img(img, z):
    """
	Remove rows with negative values in the image log.

	Args:
		img (numpy.ndarray): The image log values.
		z (numpy.ndarray): Measured depth of the image log.

	Return:
		img_new (numpy.ndarray): Non-negative image log.
		z_new (numpy.ndarray): The corresponding measured depth.
		idx (int): Indexes of the preserved rows.
	"""
    idx = np.argwhere((img >= 0).all(axis=1))
    idx = np.squeeze(idx)
    img_new = img[idx, :]
    z_new = z[idx]

    return img_new, z_new, idx


def rm_neg_log(log, z):
    """
	Remove rows with negative values in 1d log.

	Args:
		log (numpy.ndarray): The log values.
		z (numpy.ndarray): Measured depth.

	Return:
		log_new (numpy.ndarray): Non-negative log.
		z_new (numpy.ndarray): The corresponding measured depth.
		idx (int): Indexes of the preserved rows.
	"""
    idx = np.argwhere(log >= 0)
    idx = np.squeeze(idx)
    log_new = log[idx]
    z_new = z[idx]

    return log_new, z_new, idx


def azimuth_rmse(x1: np.ndarray | float, 
                 x2: np.ndarray | float) -> np.ndarray | float:
	"""
	Compute root-mean-square error (RMSE) between azimuth x1 and x2.

	Args:
		x1 (np.ndarray | float): Azimuth between 0° and 360°.
		x2 (np.ndarray | float): Azimuth between 0° and 360°.
  
	Returns:
		rmse (np.ndarray | float): RMSE between azimuth x1 and x2.
	"""
	# Inputs are arrays.
	if isinstance(x1, np.ndarray) and isinstance(x2, np.ndarray):
		if (x1 > 360).any() or (x1 < 0).any() or (x2 > 360).any() or (x2 < 0).any():
			raise ValueError("Input values can not be less than 0 or greater than 360")
		if len(x1) != len(x2):
			raise ValueError("Input arrays must have the same length, got %d and %d instead" % 
							(len(x1), len(x2)))
		x1[x1 > 180] -= 180
		x2[x2 > 180] -= 180
		n = len(x1)
	# Inputs are floats.
	else:
		if x1 > 360 or x1 < 0 or x2 > 360 or x2 < 0:
			raise ValueError("Input values can not be less than 0 or greater than 360")
		if x1 > 180:
			x1 -= 180
		if x2 > 180:
			x2 -= 180
		n = 1
	y = np.zeros((n, 3), dtype=np.float32)
	y[:, 0] = np.abs(x1 - x2)
	y[:, 1] = np.abs(x1 + 180 - x2)
	y[:, 2] = np.abs(x2 + 180 - x1)
	ymin = np.min(y, axis=1)
	rmse = np.sqrt(np.nanmean(ymin**2))
 
	return rmse


def md2tvd(md:np.ndarray, alpha:np.ndarray):
	"""
	Convert measured depth to true vertical depth.

	Args:
		md (np.ndarray): Measured depth
		alpha (np.ndarray): Borehole inclination angle, from the vertical [deg].
	"""
	alpha = np.radians(alpha)  # Degrees to radians.
	tvd = np.cumsum(np.diff(md) * np.cos(alpha[1:]))
	tvd = np.hstack(([0], tvd))
 
	return tvd


def mirror_azimuth(azi):
	"""
 	Mirroring the azimuths. 

	Args:
		azi (numpy.ndarray): The input azimuths.
  
	Returns:
		two_halves (numpy.ndarray): The mirrored azimuths.
	"""
	bin_edges = np.arange(-5, 366, 10)
	number_of_strikes, bin_edges = np.histogram(azi, bin_edges)
	# Sum the last value with the first value.
	number_of_strikes[0] += number_of_strikes[-1]
	# Sum the first half 0-180° with the second half 180-360° to achieve the "mirrored behavior" of Rose Diagrams.
	half = np.sum(np.split(number_of_strikes[:-1], 2), 0)
	two_halves = np.concatenate([half, half])

	return two_halves


def sine_function(x, A, C, D):
    """
    This is a sine function to fit natural fracture traces in image logs.
    
    Args:
    x (np.ndarray): X-coordinates of the data to fit.
    A (float): Amplitude of the sine function.
    C (float): Phase shift.
    D (float): Vertical offset.
    """
    return A * np.sin(x + C) + D


def circdiff(x1, x2):
	y1 = np.abs(x1 - x2)
	y2 = np.abs(x1 + 360 - x2)
	y3 = np.abs(x2 + 360 - x1)
	y = np.min(np.c_[y1, y2, y3], axis=1)

	return y


def colorize_mask(mask, colormap):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for label, color in colormap.items():
        color_mask[mask == label] = color

    return color_mask


def pclip_log(x, p_lo=1, p_hi=99, scale01 = True):
	"""
	x: (H,W) 单通道，任意范围，可含负值
	返回: 0~1 float32
	"""
	# Deal with negative values (e.g., -999).
	x[x < 0] = np.nan

	# Interpolate NaN.
	if np.isnan(x).any():
		x = fill_nan(x)

	# Get percentiles.
	lo, hi = np.percentile(x, (p_lo, p_hi))
	if hi - lo < 1e-6:
		return np.zeros_like(x, dtype=np.float32)

	x = np.clip(x, lo, hi)

	if scale01:
		x = (x - lo) / (hi - lo)

	return x.astype(np.float32)


def sato_hessian(
    image: np.ndarray, 
    sigmas_sato = range(1, 5), 
    sigmas_hessian = range(1, 2)
):
    image = image.astype(np.float32)
    image = minmax_scale(image)
    image_s = sato(image, sigmas_sato, black_ridges=True)
    image_sh = hessian(image_s, sigmas_hessian, black_ridges=False)
    image_sh = 1 - image_sh
    
    return image_sh.astype(np.float32)


def make_starts(H: int, h: int, overlap: float):
    if H <= h:
        return [0]
    overlap = float(np.clip(overlap, 0.0, 0.9))
    stride = max(1, int(round(h * (1.0 - overlap))))
    starts = list(range(0, H - h + 1, stride))
    if starts[-1] != H - h:
        starts.append(H - h)
    return sorted(set(starts))


def raised_cosine_weights(h: int):
    if h <= 1:
        return np.ones((h,), dtype=np.float32)
    x = np.linspace(0.0, 1.0, h, dtype=np.float32)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * x)
    w[0] = max(w[0], 1e-3)
    w[-1] = max(w[-1], 1e-3)
    return w.astype(np.float32)


def preprocess_block(block: np.ndarray, 
                     remove_negative: bool = True, 
                     fill_nan: bool = True, 
                     pclip: bool = True, 
                     minmax_scale: bool = True, 
                     p_lo: float = 1.0, 
                     p_hi: float = 99.0
    ):
    x = block.astype(np.float32).copy()
    if remove_negative:
        x[x < 0] = np.nan
    if fill_nan and np.isnan(x).any():
        x = fill_nan(x)
    if pclip:
        x = pclip_log(x, p_lo=p_lo, p_hi=p_hi, scale01=True)
    if minmax_scale:
        x = minmax_scale(x)
    return x


def random_azimuth_roll(
    log: np.ndarray,
    mask: np.ndarray = None,
    azimuth_range: tuple = (45, 135)
) -> np.ndarray:
    """
    Randomly roll image log along azimuth direction.

    Input:
        log (np.ndarray): 2D array of image log, shape [H, W]
        mask (np.ndarray): Annotated mask of the image log (optional), shape [H, W]
        azimuth_range (tuple): Roll angle range in degrees, e.g. (45, 135)

    Return:
        log_roll (np.ndarray): The rolled image log
        mask_roll (np.ndarray): The rolled mask (when mask is not None)
    """
    if log.ndim != 2:
        raise ValueError("log must be a 2D array")

    if mask is not None and mask.shape != log.shape:
        raise ValueError("log and mask must have the same shape")

    if len(azimuth_range) != 2 or azimuth_range[0] < 0 or azimuth_range[1] < azimuth_range[0]:
        raise ValueError("azimuth_range should be (min_deg, max_deg), e.g. (45, 135)")

    theta = random.uniform(*azimuth_range)
    if random.random() < 0.5:
        theta = -theta

    deg_per_pixel = 360.0 / log.shape[1]
    s = int(round(theta / deg_per_pixel))

    log_roll = np.roll(log, shift=s, axis=1)

    if mask is not None:
        mask_roll = np.roll(mask, shift=s, axis=1)
        return log_roll, mask_roll
    else:
        return log_roll


def lowres(
    x: np.ndarray,
    scale_h: float = 0.8,
    scale_w: float = 0.8,
    order_down: int = 1,
    order_up: int = 1,
    preserve_range: bool = True,
    anti_aliasing: bool = True,
) -> np.ndarray:
    """
    Reduce image log resolution anisotropically.

    Inputs:
        x (np.ndarray): Image log, in the shape of [H, W] or [C, H, W].
        scale_h (float): Scaling ratio in depth direction (0 < scale_h <= 1). Defaults to 0.8.
                         Lower ratio leads to lower resolution.
        scale_w (float): Scaling ratio in azimuth direction (0 < scale_h <= 1). Defaults to 0.8.
                         Lower ratio leads to lower resolution.
        order_down (int): Down-sampling order. Defaults to 1 (0=nearest, 1=bilinear, 3=bicubic).
        order_up (int): Up-sampling order. Defaults to 1 (0=nearest, 1=bilinear, 3=bicubic).
        preserve_range (bool): Whether to preserve the original range of log values. Defaults to True.
        anti_aliasing (bool): Whether to enable anti-aliasing when down-sampling. Defaults to True.

    Returns:
        np.ndarray: Low resolution image log with the same shape as the original log.
    """
    if not (0 < scale_h <= 1.0 and 0 < scale_w <= 1.0):
        raise ValueError("scale_h and scale_w must be in (0, 1].")

    orig_dtype = x.dtype

    if x.ndim == 2:
        H, W = x.shape
        h2 = max(1, int(round(H * scale_h)))
        w2 = max(1, int(round(W * scale_w)))

        x_low = resize(
            x,
            (h2, w2),
            order=order_down,
            mode="reflect",
            anti_aliasing=anti_aliasing,
            preserve_range=preserve_range,
        )
        x_rec = resize(
            x_low,
            (H, W),
            order=order_up,
            mode="reflect",
            anti_aliasing=False,
            preserve_range=preserve_range,
        )
        return x_rec.astype(orig_dtype, copy=False)

    elif x.ndim == 3:
        C, H, W = x.shape
        h2 = max(1, int(round(H * scale_h)))
        w2 = max(1, int(round(W * scale_w)))

        out = np.empty_like(x)
        for c in range(C):
            x_low = resize(
                x[c],
                (h2, w2),
                order=order_down,
                mode="reflect",
                anti_aliasing=anti_aliasing,
                preserve_range=preserve_range,
            )
            x_rec = resize(
                x_low,
                (H, W),
                order=order_up,
                mode="reflect",
                anti_aliasing=False,
                preserve_range=preserve_range,
            )
            out[c] = x_rec.astype(orig_dtype, copy=False)
        return out

    else:
        raise ValueError("x must be 2D [H,W] or 3D [C,H,W].")


def random_lowres(
    x: np.ndarray,
    scale_h_range=(0.7, 0.95),
    scale_w_range=(0.7, 1.0),
    order_down: int = 1,
    order_up: int = 1,
    preserve_range: bool = True,
    anti_aliasing: bool = True,
):
    """
    Reduce image log resolution at a random level.
    
    Inputs:
        x (np.ndarray): Image log, in the shape of [H, W] or [C, H, W].
        scale_h_range (tuple): Range of the scaling ratio in depth direction. Defaults to (0.7, 0.95).
        scale_w_range (tuple): Range of the scaling ratio in azimuth direciton. Defaults to (0.7, 1.0).
        order_down (int): Down-sampling order. Defaults to 1 (0=nearest, 1=bilinear, 3=bicubic).
        order_up (int): Up-sampling order. Defaults to 1 (0=nearest, 1=bilinear, 3=bicubic).
        preserve_range (bool): Whether to preserve the original range of log values. Defaults to True.
        anti_aliasing (bool): Whether to enable anti-aliasing when down-sampling. Defaults to True.
    
    Returns:
        x_aug (np.ndarray): The processed image log.
    """
    
    scale_h = random.uniform(*scale_h_range)
    scale_w = random.uniform(*scale_w_range)

    x_aug = lowres(
        x,
        scale_h=scale_h,
        scale_w=scale_w,
        order_down=order_down,
        order_up=order_up,
        preserve_range=preserve_range,
        anti_aliasing=anti_aliasing,
    )
    return x_aug


def random_gaussian_blur(
    x: np.ndarray,
    sigma_range: tuple = (0.5, 1.5)
    ):
    """
    Random Gaussian blur for numpy array.

    Parameters
    ----------
    x : np.ndarray
        Input image, shape [H, W] or [C, H, W].
    sigma_range : tuple
        Range of Gaussian sigma, e.g. (0.5, 1.5).
    Returns
    -------
    x_blur : np.ndarray
        Blurred image with the same shape as input.
    """
    
    from scipy.ndimage import gaussian_filter
    
    if not isinstance(x, np.ndarray):
        raise TypeError("x must be a numpy.ndarray")

    if x.ndim not in (2, 3):
        raise ValueError("x must be 2D [H, W] or 3D [C, H, W]")

    if len(sigma_range) != 2 or sigma_range[0] < 0 or sigma_range[1] < sigma_range[0]:
        raise ValueError("sigma_range should be (min_sigma, max_sigma), e.g. (0.5, 1.5)")

    sigma = random.uniform(*sigma_range)
    orig_dtype = x.dtype

    if x.ndim == 2:
        x_blur = gaussian_filter(x, sigma=sigma)
    else:
        x_blur = np.empty_like(x, dtype=np.float32)
        for c in range(x.shape[0]):
            x_blur[c] = gaussian_filter(x[c], sigma=sigma)

    return x_blur.astype(orig_dtype, copy=False)


def simulate_fast_logging(
    x: np.ndarray,
    depth_scale_range=(0.5, 0.9),
    blur_sigma_z_range=(0.3, 1.2),
    noise_sigma_range=(0.0, 0.03),
    contrast_range=(0.85, 1.0),
):
    """
    模拟低采样率 / 提升速度过快导致的成像质量下降。
    主要沿深度方向退化，输出尺寸保持不变。

    Parameters
    ----------
    x : np.ndarray
        输入图像，shape 支持:
        - [H, W]
        - [C, H, W]
    depth_scale_range : tuple
        深度方向降采样比例范围，越小表示退化越强。
        例如 (0.5, 0.9)
    blur_sigma_z_range : tuple
        深度方向预模糊 sigma 范围，只沿深度方向模糊，不沿方位角模糊。
    noise_sigma_range : tuple
        附加高斯噪声标准差范围。
    contrast_range : tuple
        对比度缩放范围，小于1表示对比度下降。
    p : float
        应用该增强的概率。

    Returns
    -------
    x_aug : np.ndarray
        增强后的图像，shape 与输入一致
    info : dict
        本次增强的参数
    """
    
    from scipy.ndimage import gaussian_filter

    if x.ndim not in (2, 3):
        raise ValueError("x must be [H, W] or [C, H, W]")

    orig_dtype = x.dtype
    x_work = x.astype(np.float32, copy=True)

    depth_scale = random.uniform(*depth_scale_range)
    blur_sigma_z = random.uniform(*blur_sigma_z_range)
    noise_sigma = random.uniform(*noise_sigma_range)
    contrast = random.uniform(*contrast_range)

    def _process_one(img2d: np.ndarray):
        H, W = img2d.shape

        # 1) 仅沿深度方向做低通，模拟纵向分辨率下降
        img_blur = gaussian_filter(img2d, sigma=(blur_sigma_z, 0.0))

        # 2) 仅沿深度方向降采样
        H_ds = max(2, int(round(H * depth_scale)))
        img_ds = resize(
            img_blur,
            (H_ds, W),
            order=1,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32)

        # 3) 再恢复到原尺寸
        img_rec = resize(
            img_ds,
            (H, W),
            order=1,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32)

        # 4) 轻微对比度下降
        mu = img_rec.mean()
        img_rec = (img_rec - mu) * contrast + mu

        # 5) 轻微加噪，模拟高速测量导致信噪比变差
        if noise_sigma > 0:
            img_rec = img_rec + noise_sigma * np.random.randn(H, W).astype(np.float32)

        return img_rec

    if x_work.ndim == 2:
        x_aug = _process_one(x_work)
    else:
        C, H, W = x_work.shape
        x_aug = np.empty_like(x_work, dtype=np.float32)
        for c in range(C):
            x_aug[c] = _process_one(x_work[c])

    return x_aug.astype(orig_dtype, copy=False), {
        "applied": True,
        "depth_scale": depth_scale,
        "blur_sigma_z": blur_sigma_z,
        "noise_sigma": noise_sigma,
        "contrast": contrast,
    }
    
    
import random
import numpy as np


def simulate_sparse_depth_sampling(
    x: np.ndarray,
    step_range: tuple = (2, 4),
    reconstruct: str = "repeat"
):
    """
    模拟低采样率 / 提升速度过快导致的深度向质量下降。
    通过“跳行采样 + 重复或插值恢复”实现，输出尺寸保持不变。

    Parameters
    ----------
    x : np.ndarray
        输入图像，支持:
        - [H, W]
        - [C, H, W]
    step_range : tuple
        深度方向稀疏采样步长范围，例如 (2, 4) 表示每隔 2~4 行取一行。
        步长越大，退化越强。
    p : float
        应用该增强的概率。
    reconstruct : str
        恢复方式:
        - "repeat": 采样行在区间内重复，条带感更明显
        - "interp": 用线性插值恢复，结果更平滑

    Returns
    -------
    x_aug : np.ndarray
        增强后的图像，shape 与输入一致
    info : dict
        本次增强参数
    """
    if not isinstance(x, np.ndarray):
        raise TypeError("x must be a numpy.ndarray")

    if x.ndim not in (2, 3):
        raise ValueError("x must be [H, W] or [C, H, W]")

    if len(step_range) != 2 or step_range[0] < 1 or step_range[1] < step_range[0]:
        raise ValueError("step_range should be like (2, 4)")

    if reconstruct not in ("repeat", "interp"):
        raise ValueError("reconstruct must be 'repeat' or 'interp'")

    step = random.randint(step_range[0], step_range[1])
    orig_dtype = x.dtype

    def _process_one(img2d: np.ndarray):
        H, W = img2d.shape

        # 随机起始偏移，避免总是从第0行开始采样
        offset = random.randint(0, max(0, step - 1))
        sampled_idx = np.arange(offset, H, step)

        # 保险：至少保留首尾，避免插值/重复时边界太差
        sampled_idx = np.unique(np.concatenate([
            np.array([0], dtype=int),
            sampled_idx.astype(int),
            np.array([H - 1], dtype=int)
        ]))

        sampled = img2d[sampled_idx, :]   # [Hs, W]

        if reconstruct == "repeat":
            out = np.empty_like(img2d, dtype=np.float32)
            for i in range(len(sampled_idx) - 1):
                s0 = sampled_idx[i]
                s1 = sampled_idx[i + 1]
                out[s0:s1, :] = sampled[i]
            out[sampled_idx[-1]:, :] = sampled[-1]
            return out.astype(np.float32), offset

        else:  # reconstruct == "interp"
            full_idx = np.arange(H)
            out = np.empty_like(img2d, dtype=np.float32)
            for j in range(W):
                out[:, j] = np.interp(
                    full_idx,
                    sampled_idx,
                    sampled[:, j]
                ).astype(np.float32)
            return out.astype(np.float32), offset

    if x.ndim == 2:
        x_aug, offset = _process_one(x.astype(np.float32, copy=False))
    else:
        C, H, W = x.shape
        x_aug = np.empty_like(x, dtype=np.float32)
        offset = None
        for c in range(C):
            x_aug[c], offset_c = _process_one(x[c].astype(np.float32, copy=False))
            if offset is None:
                offset = offset_c

    return x_aug.astype(orig_dtype, copy=False), {
        "applied": True,
        "step": step,
        "offset": offset,
        "reconstruct": reconstruct,
    }
