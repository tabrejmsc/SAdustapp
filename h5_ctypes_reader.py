"""Tiny reader for NetCDF-4 / HDF5 files through the HDF5 C library (ctypes), for machines that have
libhdf5 but no h5py / netCDF4 Python package. Used by fetch_modis_fds.py as a last fallback.

Supports what the MODIS dust-storm files need: list root variables, read 1-D/3-D float datasets,
read a hyperslab (start/count per dimension). Compression filters are handled by libhdf5 itself.
"""
import ctypes as ct
import ctypes.util
import numpy as np

_lib = None
hid_t, herr_t, hsize_t = ct.c_int64, ct.c_int, ct.c_ulonglong


class _GInfo(ct.Structure):
    _fields_ = [("storage_type", ct.c_int), ("nlinks", hsize_t), ("max_corder", ct.c_int64), ("mounted", ct.c_bool)]


def _load():
    global _lib
    if _lib is not None:
        return _lib
    names = [ctypes.util.find_library(n) for n in ("hdf5", "hdf5_serial")]
    names += ["libhdf5_serial.so.103", "libhdf5.so.103", "libhdf5.so", "libhdf5_serial.so", "hdf5.dll", "libhdf5.dylib"]
    last = None
    for n in [n for n in names if n]:
        try:
            lib = ct.CDLL(n)
            break
        except OSError as e:
            last = e
    else:
        raise OSError(f"libhdf5 not found ({last})")
    lib.H5open()
    lib.H5Fopen.restype = hid_t; lib.H5Fopen.argtypes = [ct.c_char_p, ct.c_uint, hid_t]
    lib.H5Fclose.argtypes = [hid_t]
    lib.H5Dopen2.restype = hid_t; lib.H5Dopen2.argtypes = [hid_t, ct.c_char_p, hid_t]
    lib.H5Dclose.argtypes = [hid_t]
    lib.H5Dget_space.restype = hid_t; lib.H5Dget_space.argtypes = [hid_t]
    lib.H5Sclose.argtypes = [hid_t]
    lib.H5Sget_simple_extent_ndims.argtypes = [hid_t]
    lib.H5Sget_simple_extent_dims.argtypes = [hid_t, ct.POINTER(hsize_t), ct.POINTER(hsize_t)]
    lib.H5Sselect_hyperslab.argtypes = [hid_t, ct.c_int, ct.POINTER(hsize_t), ct.POINTER(hsize_t), ct.POINTER(hsize_t), ct.POINTER(hsize_t)]
    lib.H5Screate_simple.restype = hid_t; lib.H5Screate_simple.argtypes = [ct.c_int, ct.POINTER(hsize_t), ct.POINTER(hsize_t)]
    lib.H5Dread.argtypes = [hid_t, hid_t, hid_t, hid_t, hid_t, ct.c_void_p]
    lib.H5Gget_info.argtypes = [hid_t, ct.POINTER(_GInfo)]
    lib.H5Lget_name_by_idx.restype = ct.c_ssize_t
    lib.H5Lget_name_by_idx.argtypes = [hid_t, ct.c_char_p, ct.c_int, ct.c_int, hsize_t, ct.c_char_p, ct.c_size_t, hid_t]
    lib.H5Oexists_by_name = getattr(lib, "H5Oexists_by_name", None)
    lib._NATIVE_DOUBLE = hid_t.in_dll(lib, "H5T_NATIVE_DOUBLE_g").value
    _lib = lib
    return lib


class H5File:
    def __init__(self, path):
        self.lib = _load()
        self.fid = self.lib.H5Fopen(str(path).encode(), 0, 0)  # H5F_ACC_RDONLY, H5P_DEFAULT
        if self.fid < 0:
            raise OSError(f"HDF5 could not open {path}")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        if self.fid >= 0:
            self.lib.H5Fclose(self.fid)
            self.fid = -1

    def names(self):
        info = _GInfo()
        self.lib.H5Gget_info(self.fid, ct.byref(info))
        out = []
        for i in range(info.nlinks):
            buf = ct.create_string_buffer(512)
            self.lib.H5Lget_name_by_idx(self.fid, b".", 0, 0, i, buf, 512, 0)
            out.append(buf.value.decode())
        return out

    def shape(self, name):
        did = self.lib.H5Dopen2(self.fid, name.encode(), 0)
        if did < 0:
            raise KeyError(name)
        sid = self.lib.H5Dget_space(did)
        nd = self.lib.H5Sget_simple_extent_ndims(sid)
        dims = (hsize_t * nd)()
        self.lib.H5Sget_simple_extent_dims(sid, dims, None)
        self.lib.H5Sclose(sid); self.lib.H5Dclose(did)
        return tuple(int(d) for d in dims)

    def read(self, name, start=None, count=None):
        """Read a dataset (or a hyperslab) as float64."""
        lib = self.lib
        did = lib.H5Dopen2(self.fid, name.encode(), 0)
        if did < 0:
            raise KeyError(name)
        fsp = lib.H5Dget_space(did)
        nd = lib.H5Sget_simple_extent_ndims(fsp)
        dims = (hsize_t * nd)()
        lib.H5Sget_simple_extent_dims(fsp, dims, None)
        if start is None:
            count = [int(d) for d in dims]
            start = [0] * nd
        arr = np.empty(count, dtype="float64")
        st, cn = (hsize_t * nd)(*start), (hsize_t * nd)(*count)
        lib.H5Sselect_hyperslab(fsp, 0, st, None, cn, None)  # H5S_SELECT_SET
        msp = lib.H5Screate_simple(nd, cn, None)
        rc = lib.H5Dread(did, lib._NATIVE_DOUBLE, msp, fsp, 0, arr.ctypes.data_as(ct.c_void_p))
        lib.H5Sclose(msp); lib.H5Sclose(fsp); lib.H5Dclose(did)
        if rc < 0:
            raise OSError(f"H5Dread failed for {name}")
        return arr
