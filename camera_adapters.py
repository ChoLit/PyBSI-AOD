import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np


class CameraAdapterError(RuntimeError):
    pass


def scan_camera_settings(cam, edge):
    # Read only before arming. Normalize tuples and SDK scalar types for JSON comparison.
    if getattr(cam,'is_pvcam',False):
        raw=cam.raw_camera
        settings={}
        for key in ('gain','readout_port','speed_table_index','binning','bit_depth','exp_mode'):
            value=edge if key=='exp_mode' and edge is not None else getattr(raw,key,None)
            if isinstance(value,(tuple,list)):
                value=[int(v) for v in value]
            elif isinstance(value,np.generic):
                value=value.item()
            settings[key]=value
        return settings
    if hasattr(cam,'tucsen_settings_snapshot'):
        info=cam.tucsen_settings_snapshot()
        settings={k:v for k,v in info.items() if k not in ('sdk_root','exposure_ms')}
        for name in ('BinningHorizontal','BinningVertical','ReadoutSpeed','SensorReadoutMode','Gain'):
            if cam.feature_readable(name):
                value=cam.get_int_feature(name)
                if value is None:value=cam.get_enum_feature(name)
                if value is None:value=cam.get_float_feature(name)
                settings[name]=value
        return settings
    return {}


def acquisition_plan(cam, count, choice, requested):
    """count is the number of exposures per camera arm, not per scan."""
    mode = "live" if count is None else "sequence"
    plan = dict(mode=mode, arm_frames=count, buffer_frames=16 if count is None else count,
                writer_capacity=32, estimated_frame_bytes=None)
    if not getattr(cam, "is_pvcam", False):
        if choice=="循环" and count and count>1:
            raise CameraAdapterError("循环序列仅适用于 PVCAM，请选择自动模式")
        return plan
    raw=cam.raw_camera
    x,y=map(int,raw.shape())
    if min(x,y)<=0:
        raise CameraAdapterError("相机 ROI 尺寸无效")
    size=x*y*max(2,(int(raw.bit_depth)+7)//8)+4096
    budget=256*1024**2
    limit=budget//size
    plan.update(estimated_frame_bytes=size,writer_capacity=max(2,min(128, budget//size)))
    if count is not None:
        oversized=count>min(65535,limit)
        if choice=="整组" and oversized:
            raise CameraAdapterError(f"整组采集超过安全预算，当前 ROI 每次最多 {min(limit,65535)} 帧。请选择自动或循环。")
        if count==1 and size>budget:
            raise CameraAdapterError("单帧过大，请缩小相机 ROI")
        if count>1 and (choice=="循环" or oversized):
            plan["mode"]="ring"
    if plan["mode"]!="sequence":
        if limit<4:
            raise CameraAdapterError("循环缓冲不足 4 帧，请缩小相机 ROI")
        plan["buffer_frames"]=min(limit,16 if count is None else max(4,min(256,int(requested))))
    return plan


class PVCAMCameraAdapter:
    # Camera.poll_frame(copyData=True) returns an owned copy of the DMA image.
    owned_frames = True
    backend_name = "PVCAM"
    supports_settings = True
    is_pvcam = True

    def __init__(self):
        self._pvc = None
        self._const = None
        self._camera_class = None
        self._aborted = False
        self._cam = None

    def open(self):
        from pyvcam import pvc
        from pyvcam import constants as const
        from pyvcam.camera import Camera

        self._pvc = pvc
        self._const = const
        self._camera_class = Camera
        pvc.init_pvcam()
        self._cam = next(Camera.detect_camera())
        self._cam.open()
        self.last_frame_id=0

    def close(self):
        try:
            if self._cam:
                self._cam.close()
        finally:
            if self._pvc:
                self._pvc.uninit_pvcam()
            self._cam = None

    def abort(self):
        # PyVCAM 2.1.5 abort deregisters EOF and frees the DMA buffer itself.
        if not self._aborted:
            self._cam.abort()
            self._aborted=True

    def finish(self):
        if not self._aborted:
            return self._cam.finish()

    @property
    def temperature_c(self):
        return self._cam.temp

    @property
    def raw_camera(self):
        return self._cam

    @property
    def name(self):
        return getattr(self._cam, "name", "PVCAM")

    @property
    def driver_version(self):
        return self._cam.driver_version

    @property
    def cam_fw(self):
        return self._cam.cam_fw

    @property
    def exp_time(self):
        return self._cam.exp_time

    @exp_time.setter
    def exp_time(self, value):
        self._cam.exp_time = value

    @property
    def sensor_size(self):
        return self._cam.sensor_size

    def exposure_limits(self):
        max_value = self._pvc.get_param(self._cam.handle, self._const.PARAM_EXPOSURE_TIME, self._const.ATTR_MAX)
        min_value = self._pvc.get_param(self._cam.handle, self._const.PARAM_EXPOSURE_TIME, self._const.ATTR_MIN)
        return float(min_value), float(max_value)

    @property
    def post_processing_table(self):
        return self._cam.post_processing_table

    def set_post_processing_param(self, *args, **kwargs):
        return self._cam.set_post_processing_param(*args, **kwargs)

    def get_frame(self, exp_time=None):
        return self._cam.get_frame(exp_time=exp_time)

    def start_seq(self, exp_time, num_frames):
        self._aborted=False
        return self._cam.start_seq(exp_time=exp_time, num_frames=num_frames)

    def start_live(self, exp_time, buffer_frame_count=16):
        self._aborted=False
        return self._cam.start_live(exp_time=exp_time, buffer_frame_count=buffer_frame_count)

    def poll_frame(self):
        return self._cam.poll_frame()

    def poll_sequence_frame(self):
        # PyVCAM 2.1.5 wakes on EOF; its native timeout granularity is 5 s.
        try:
            return self._cam.poll_frame(timeout_ms=5000, oldestFrame=True, copyData=True)
        except RuntimeError as exc:
            if not str(exc).lower().startswith('frame timeout'):
                raise
            return None

    def reset_rois(self):
        return self._cam.reset_rois()

    def set_roi(self, x, y, width, height):
        return self._cam.set_roi(x, y, width, height)

    def load_experiment_defaults(self):
        self._cam.temp_setpoint = -2000
        fanset = self._pvc.read_enum(self._cam.handle, self._const.PARAM_FAN_SPEED_SETPOINT)["Medium"]
        self._pvc.set_param(self._cam.handle, self._const.PARAM_FAN_SPEED_SETPOINT, fanset)
        self._cam.exp_out_mode = self._cam.exp_out_modes["Any Row"]
        self._cam.exp_mode = self._cam.exp_modes["Edge Trigger"]
        self._cam.speed_table_index = 1
        self._cam.gain = 1
        for name in ["DESPECKLE BRIGHT LOW", "DESPECKLE BRIGHT HIGH", "DESPECKLE DARK LOW", "DESPECKLE DARK HIGH", "DENOISING", "QUANTVIEW"]:
            self._cam.set_post_processing_param(name, "ENABLED", 0)
        self._cam.set_param(self._const.PARAM_ADC_OFFSET, 0)


class TucsenCameraAdapter:
    backend_name = "Tucsen"
    supports_settings = True
    is_pvcam = False

    def __init__(self, sdk_root=r"C:\Program Files\Tucsen\TUCamSDK V3 Beta", index=0):
        self.sdk_root = Path(sdk_root)
        self.local_sdk_root = Path(__file__).resolve().parent / "vendor" / "tucsen"
        self.index = int(index)
        self.api = None
        self.defs = None
        self.handle = None
        self.pool_handle = None
        self._device_info = None
        self._exp_time_ms = 23.0
        self._started_at = None
        self._frame_counter = 0
        self._dll_dir_handle = None

    def _load_sdk(self):
        sdk_root = self._resolve_sdk_root()
        python_dir = sdk_root / "include" / "python"
        runtime_dir = sdk_root / "runtime" / "windows" / "x64"
        if not python_dir.exists():
            raise CameraAdapterError(f"Tucsen Python SDK not found: {python_dir}")
        if not runtime_dir.exists():
            raise CameraAdapterError(f"Tucsen runtime not found: {runtime_dir}")
        if str(python_dir) not in sys.path:
            sys.path.insert(0, str(python_dir))
        os.environ["PATH"] = str(runtime_dir) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            self._dll_dir_handle = os.add_dll_directory(str(runtime_dir))

        from TucApi import TucApi
        import TucDefine as defs

        self.api = TucApi()
        self.defs = defs

    def _resolve_sdk_root(self):
        for root in [self.local_sdk_root, self.sdk_root]:
            python_file = root / "include" / "python" / "TucApi.py"
            dll_file = root / "runtime" / "windows" / "x64" / "TUCam.dll"
            if python_file.exists() and dll_file.exists():
                self.sdk_root = root
                return root
        return self.sdk_root

    def _check(self, status, action):
        if status != self.defs.TUC_STATUS.TUC_STATUS_OK:
            raise CameraAdapterError(f"Tucsen {action} failed, status={status}")

    @staticmethod
    def _bytes(value):
        if isinstance(value, bytes):
            return value.split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
        return bytes(value).split(b"\x00", 1)[0].decode("utf-8", errors="ignore")

    def open(self):
        self._load_sdk()
        self._check(self.api.TucInitialize(self.defs.TUC_LOG_LEVEL.TUC_LOG_LEVEL_WARNING), "initialize")
        status, count = self.api.TucDeviceEnumerate()
        self._check(status, "enumerate")
        if count <= self.index:
            raise CameraAdapterError(f"No Tucsen camera found at index {self.index}; found {count}")
        status, info = self.api.TucGetDeviceInfo(self.index)
        self._check(status, "get device info")
        self._device_info = info
        status, handle = self.api.TucDeviceOpen(self.index, self.defs.TUC_OPEN_POLICY.TUC_OPEN_POLICY_EXCLUSIVE)
        self._check(status, "open device")
        self.handle = handle
        self._exp_time_ms = self._read_exposure_ms(default=self._exp_time_ms)
        self._allocate_buffers()

    def close(self):
        try:
            self.finish()
        except Exception:
            pass
        try:
            self._destroy_buffers()
        except Exception:
            pass
        try:
            if self.api and self.handle:
                self.api.TucDeviceClose(self.handle)
        finally:
            self.handle = None
            if self.api:
                self.api.TucTerminate()
            if self._dll_dir_handle:
                self._dll_dir_handle.close()
                self._dll_dir_handle = None

    def _allocate_buffers(self, count=8):
        self._destroy_buffers()
        status, pool = self.api.TucBuffersAllocAndAnnounce(self.handle, count)
        self._check(status, "allocate buffers")
        self.pool_handle = pool

    def _destroy_buffers(self):
        if self.api and self.handle and self.pool_handle:
            self.api.TucBuffersRevokeAndDestroy(self.handle, self.pool_handle)
        self.pool_handle = None

    @property
    def name(self):
        if not self._device_info:
            return "Tucsen"
        return self._bytes(self._device_info.modelName) or self._bytes(self._device_info.fullName) or "Tucsen"

    @property
    def driver_version(self):
        return "TUCamSDK V3"

    @property
    def cam_fw(self):
        if self.handle:
            status, value = self.api.TucGetFeatureString(self.handle, "DeviceFirmwareVersion")
            if status == self.defs.TUC_STATUS.TUC_STATUS_OK and value:
                return value
        if self._device_info:
            return self._bytes(self._device_info.deviceVersion)
        return ""

    @property
    def exp_time(self):
        return self._exp_time_ms

    @exp_time.setter
    def exp_time(self, value):
        value = float(value)
        self._exp_time_ms = value
        if self.handle:
            microseconds = int(round(value * 1000.0))
            status = self.api.TucSetFeatureInt64(self.handle, "ExposureTime", microseconds)
            if status != self.defs.TUC_STATUS.TUC_STATUS_OK:
                status = self.api.TucSetFeatureFloat(self.handle, "ExposureTime", float(microseconds))
            self._check(status, "set exposure")

    @property
    def temperature_c(self):
        for name in ("SensorTemperature","DeviceTemperature"):
            if self.feature_readable(name):
                value=self.get_float_feature(name)
                if value is not None:
                    return value
                value=self.get_int_feature(name)
                if value is not None:
                    return value
        return None

    def _read_exposure_ms(self, default=23.0):
        if not self.handle:
            return float(default)
        status, value = self.api.TucGetFeatureInt64(self.handle, "ExposureTime")
        if status == self.defs.TUC_STATUS.TUC_STATUS_OK:
            return float(value) / 1000.0
        status, value = self.api.TucGetFeatureFloat(self.handle, "ExposureTime")
        if status == self.defs.TUC_STATUS.TUC_STATUS_OK:
            return float(value) / 1000.0
        return float(default)

    @property
    def sensor_size(self):
        width = self._feature_int("Width", 2048)
        height = self._feature_int("Height", 2048)
        return int(width), int(height)

    def exposure_limits(self):
        status, info = self.api.TucGetFeatureInt64Info(self.handle, "ExposureTime")
        if status == self.defs.TUC_STATUS.TUC_STATUS_OK:
            return max(0.001, info.minimum / 1000.0), max(0.001, info.maximum / 1000.0)
        status, info = self.api.TucGetFeatureFloatInfo(self.handle, "ExposureTime")
        if status == self.defs.TUC_STATUS.TUC_STATUS_OK:
            return max(0.001, info.minimum / 1000.0), max(0.001, info.maximum / 1000.0)
        return 0.001, 600000.0

    def _feature_int(self, name, fallback):
        status, value = self.api.TucGetFeatureInt64(self.handle, name)
        return value if status == self.defs.TUC_STATUS.TUC_STATUS_OK else fallback

    def feature_readable(self, name):
        if not self.api or not self.handle:
            return False
        status, readable = self.api.TucIsFeatureReadable(self.handle, name)
        return status == self.defs.TUC_STATUS.TUC_STATUS_OK and readable

    def feature_writable(self, name):
        if not self.api or not self.handle:
            return False
        status, writable = self.api.TucIsFeatureWritable(self.handle, name)
        return status == self.defs.TUC_STATUS.TUC_STATUS_OK and writable

    def get_int_feature(self, name, fallback=None):
        status, value = self.api.TucGetFeatureInt64(self.handle, name)
        if status == self.defs.TUC_STATUS.TUC_STATUS_OK:
            return int(value)
        return fallback

    def get_float_feature(self, name, fallback=None):
        status, value = self.api.TucGetFeatureFloat(self.handle, name)
        if status == self.defs.TUC_STATUS.TUC_STATUS_OK:
            return float(value)
        return fallback

    def get_bool_feature(self, name, fallback=None):
        status, value = self.api.TucGetFeatureBool(self.handle, name)
        if status == self.defs.TUC_STATUS.TUC_STATUS_OK:
            return bool(value)
        return fallback

    def get_enum_feature(self, name, fallback=None):
        status, value = self.api.TucGetFeatureEnum(self.handle, name)
        if status == self.defs.TUC_STATUS.TUC_STATUS_OK:
            return int(value)
        return fallback

    def int_range(self, name, fallback_min=0, fallback_max=2147483647, fallback_current=0):
        status, info = self.api.TucGetFeatureInt64Info(self.handle, name)
        if status == self.defs.TUC_STATUS.TUC_STATUS_OK:
            return int(info.minimum), int(info.maximum), int(info.currentValue)
        current = self.get_int_feature(name, fallback_current)
        return int(fallback_min), int(fallback_max), int(current if current is not None else fallback_current)

    def tucsen_settings_snapshot(self):
        width, height = self.sensor_size
        return {
            "sdk_root": str(self.sdk_root),
            "exposure_ms": float(self.exp_time),
            "auto_exposure": self.get_enum_feature("AutoExposure", self.get_bool_feature("AutoExposure", 0)),
            "gain_digital": self.get_int_feature("GainDigital", 0),
            "trigger_mode": self.get_enum_feature("TriggerMode", 0),
            "trigger_multiple": self.get_int_feature("TriggerMultipleImages", self.get_int_feature("TriggerFrames", 1)),
            "trigger_edge": self.get_enum_feature("TriggerInputEdge", self.get_enum_feature("TriggerActivation", 0)),
            "offset_x": self.get_int_feature("OffsetX", 0),
            "offset_y": self.get_int_feature("OffsetY", 0),
            "width": width,
            "height": height,
        }

    def apply_tucsen_settings(self, settings):
        if "exposure_ms" in settings:
            self.exp_time = settings["exposure_ms"]
        if "auto_exposure" in settings:
            value = int(settings["auto_exposure"])
            if not self._set_feature_enum_if_supported("AutoExposure", value):
                try:
                    self.api.TucSetFeatureBool(self.handle, "AutoExposure", bool(value))
                except Exception:
                    pass
        if settings.get("gain_enabled"):
            value = int(settings.get("gain_digital", 0))
            if not self._set_feature_int_if_supported("GainDigital", value):
                self._set_feature_enum_if_supported("GainDigital", value)
        if settings.get("trigger_enabled"):
            self._set_feature_enum_if_supported("TriggerMode", int(settings.get("trigger_mode", 0)))
            frames = int(settings.get("trigger_multiple", 1))
            if not self._set_feature_int_if_supported("TriggerMultipleImages", frames):
                self._set_feature_int_if_supported("TriggerFrames", frames)
            edge = int(settings.get("trigger_edge", 0))
            if not self._set_feature_enum_if_supported("TriggerInputEdge", edge):
                self._set_feature_enum_if_supported("TriggerActivation", edge)
        if settings.get("roi_enabled"):
            self.set_roi(
                int(settings.get("offset_x", 0)) + 1,
                int(settings.get("offset_y", 0)) + 1,
                int(settings.get("width", self.sensor_size[0])),
                int(settings.get("height", self.sensor_size[1])),
            )

    def _set_feature_int_if_supported(self, name, value):
        status = self.api.TucSetFeatureInt64(self.handle, name, int(value))
        return status == self.defs.TUC_STATUS.TUC_STATUS_OK

    def _set_feature_enum_if_supported(self, name, value):
        status = self.api.TucSetFeatureEnum(self.handle, name, int(value))
        return status == self.defs.TUC_STATUS.TUC_STATUS_OK

    def reset_rois(self):
        if self._set_feature_enum_if_supported("RegionSelector", 1):
            self._set_feature_enum_if_supported("RegionMode", 0)
        for name in ("OffsetX", "OffsetY"):
            self._set_feature_int_if_supported(name, 0)
        for name, value in (("Width", self._feature_max("Width", 2048)), ("Height", self._feature_max("Height", 2048))):
            self._set_feature_int_if_supported(name, value)
        self._allocate_buffers()

    def _feature_max(self, name, fallback):
        status, info = self.api.TucGetFeatureInt64Info(self.handle, name)
        return info.maximum if status == self.defs.TUC_STATUS.TUC_STATUS_OK else fallback

    def set_roi(self, x, y, width, height):
        offset_x = max(0, int(x) - 1)
        offset_y = max(0, int(y) - 1)
        width = max(1, int(width))
        height = max(1, int(height))
        if self._set_feature_enum_if_supported("RegionSelector", 1):
            self._set_feature_enum_if_supported("RegionMode", 1)
        for name, value in (("Width", width), ("Height", height), ("OffsetX", offset_x), ("OffsetY", offset_y)):
            if not self._set_feature_int_if_supported(name, value):
                raise CameraAdapterError(f"Tucsen ROI feature {name} is not writable")
        self._allocate_buffers()

    def start_seq(self, exp_time, num_frames):
        self.exp_time = exp_time
        self.finish()
        if not self.pool_handle:
            self._allocate_buffers()
        status = self.api.TucAcquisitionStart(self.handle, self.defs.TUC_ACQ_START_FLAGS.TUC_ACQ_START_FLAGS_DEFAULT, int(num_frames))
        self._check(status, "start acquisition")
        self._started_at = time.monotonic()
        self._frame_counter = 0

    def start_live(self, exp_time, buffer_frame_count=16):
        self.exp_time = exp_time
        self.finish()
        if not self.pool_handle:
            self._allocate_buffers(max(4, min(16, int(buffer_frame_count))))
        status = self.api.TucAcquisitionStart(self.handle, self.defs.TUC_ACQ_START_FLAGS.TUC_ACQ_START_FLAGS_DEFAULT, 0)
        self._check(status, "start live")
        self._started_at = time.monotonic()
        self._frame_counter = 0

    def poll_frame(self):
        timeout = max(5000, int(self._exp_time_ms + 2500))
        status, image_info = self.api.TucAcquisitionWait(self.handle, timeout)
        self._check(status, "wait frame")
        image = self._image_to_numpy(image_info)
        self._frame_counter += 1
        elapsed = max(1e-6, time.monotonic() - (self._started_at or time.monotonic()))
        fps = self._frame_counter / elapsed
        return {"pixel_data": image}, fps, self._frame_counter

    def get_frame(self, exp_time=None):
        self.start_seq(self._exp_time_ms if exp_time is None else exp_time, 1)
        try:
            frame, _fps, _count = self.poll_frame()
            return frame["pixel_data"]
        finally:
            self.finish()

    def _image_to_numpy(self, image_info):
        if not image_info.data:
            raise CameraAdapterError("Tucsen returned an empty image buffer")
        width = int(image_info.width)
        height = int(image_info.height)
        bytes_per_pixel = max(1, int(image_info.bytesPerElement))
        dtype = np.uint8 if bytes_per_pixel == 1 else np.uint16
        row_bytes = int(image_info.widthStep) if image_info.widthStep else width * bytes_per_pixel
        total_bytes = row_bytes * height
        buffer_type = ctypes.c_ubyte * total_bytes
        raw = np.ctypeslib.as_array(buffer_type.from_address(int(image_info.data)))
        rows = raw.reshape(height, row_bytes)
        pixels = rows[:, : width * bytes_per_pixel]
        return pixels.copy().view(dtype).reshape(height, width)

    def abort(self):
        if self.api and self.handle:
            self.api.TucAcquisitionAbort(self.handle)

    def finish(self):
        if self.api and self.handle:
            try:
                self.api.TucAcquisitionAbort(self.handle)
            except Exception:
                pass
            self.api.TucAcquisitionStop(self.handle, self.defs.TUC_ACQ_STOP_FLAGS.TUC_ACQ_STOP_FLAGS_DEFAULT)

    def load_experiment_defaults(self):
        return None


def create_camera_adapter(backend, sdk_root=None, index=0):
    key = (backend or "PVCAM").strip().lower()
    if key in {"pvcam", "photometrics", "current", "existing"}:
        return PVCAMCameraAdapter()
    if key in {"tucsen", "tucam", "tucam sdk", "图鑫"}:
        return TucsenCameraAdapter(sdk_root=sdk_root or r"C:\Program Files\Tucsen\TUCamSDK V3 Beta", index=index)
    raise CameraAdapterError(f"Unknown camera backend: {backend}")
