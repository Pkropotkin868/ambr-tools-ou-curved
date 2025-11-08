from numpy.typing import ArrayLike

__all__ = []

def clean_detector_edges(sinogram: ArrayLike, blank: ArrayLike, bad_columns: tuple[int]) -> ArrayLike:

    if sinogram.shape == blank.shape:
        for column in bad_columns:
            sinogram[:,column,:] = blank[:,column,:]
    else:
        for column in bad_columns:
            sinogram[:,column,:] *= 0
            sinogram[:,column,:] += blank[:,0,...]

    return sinogram

def fix_bad_rows(sinogram: ArrayLike, bad_rows: tuple[int]) -> ArrayLike:

    na, nu, nv = sinogram.shape

    for row in bad_rows:
        if row < 0:
            r0 = sinogram[:,0:nu//2,-row-1]
            r1 = sinogram[:,0:nu//2,-row+2]
            sinogram[:,0:nu//2,-row] = (r0+r1)/2
        else:
            r0 = row-1
            r1 = row+2
            r0 = sinogram[:,nu//2:-1,row-1]
            r1 = sinogram[:,nu//2:-1,row+2]
            sinogram[:,nu//2:-1,row] = (r0+r1)/2

    return sinogram

def fix_bad_pixels(sinogram: ArrayLike, bad_pixels) -> ArrayLike:

    for pixel in bad_pixels:
        x00 = sinogram[:,pixel[0]-1,pixel[1]-1]
        x01 = sinogram[:,pixel[0]-1,pixel[1]+0]
        x02 = sinogram[:,pixel[0]-1,pixel[1]+1]
        x10 = sinogram[:,pixel[0]+0,pixel[1]-1]
        x12 = sinogram[:,pixel[0]+0,pixel[1]+1]
        x20 = sinogram[:,pixel[0]+1,pixel[1]-1]
        x21 = sinogram[:,pixel[0]+1,pixel[1]+0]
        x22 = sinogram[:,pixel[0]+1,pixel[1]+1]
        x = (x00+x01+x02+x10+x12+x20+x21+x22)/8
        sinogram[:,pixel[0],pixel[1]] = x

    return sinogram
