/* (C)2023 */
package viritualisres.phonevr;

import android.Manifest;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.AudioManager;
import android.net.Uri;
import android.opengl.GLSurfaceView;
import android.os.BatteryManager;
import android.os.Build.VERSION;
import android.os.Build.VERSION_CODES;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.provider.Settings;
import android.util.DisplayMetrics;
import android.util.Log;
import android.util.Size;
import android.view.Display;
import android.view.GestureDetector;
import android.view.HapticFeedbackConstants;
import android.view.KeyEvent;
import android.view.MenuInflater;
import android.view.MenuItem;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.View;
import android.view.WindowManager;
import android.widget.PopupMenu;
import android.widget.Toast;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

public class ALVRActivity extends AppCompatActivity
        implements PopupMenu.OnMenuItemClickListener, BatteryLevelListener {

    static {
        System.loadLibrary("native-lib-alvr");
    }

    private static final String TAG = ALVRActivity.class.getSimpleName() + "-Java";

    // Permission request codes
    private static final int PERMISSIONS_REQUEST_CODE = 2;
    private static final int CAMERA_PERMISSION_REQUEST_CODE = 3;

    private GLSurfaceView glView;
    private boolean enableARCore;
    private boolean passthroughEnabled;
    private boolean flatScreenEnabled;
    private int flatScreenEye;
    private boolean pendingRecordAudioPrompt;
    private boolean cameraPermissionRequested;
    private boolean pendingPassthroughAfterPermission;
    private boolean cameraRationaleBeforeRequest;
    private long cameraPermissionRequestStartMs;
    private boolean volumeDownLongPressHandled;
    private float targetRefreshRateHz = 60.0f;
    private GestureDetector vrGestureDetector;

    // Camera2 fallback state for Room-Peek when ARCore is disabled in Settings or unsupported.
    private final Object camera2Lock = new Object();
    private HandlerThread camera2Thread;
    private Handler camera2Handler;
    private CameraDevice fallbackCameraDevice;
    private CameraCaptureSession fallbackCaptureSession;
    private SurfaceTexture fallbackSurfaceTexture;
    private Surface fallbackPreviewSurface;
    private int fallbackTextureId;
    private int fallbackCamWidth;
    private int fallbackCamHeight;
    private int fallbackSensorOrientation = 90;
    private boolean fallbackFrameAvailable;
    private boolean fallbackHasFrame;
    private boolean fallbackCameraOpening;
    private final float[] fallbackTexMatrix = new float[16];

    private final BatteryMonitor bMonitor = new BatteryMonitor(this);

    public static class BatteryMonitor extends BroadcastReceiver {
        private final BatteryLevelListener listener;

        public BatteryMonitor(BatteryLevelListener listener) {
            this.listener = listener;
        }

        public void startMonitoring(Context context) {
            // Register BroadcastReceiver to monitor battery level changes
            IntentFilter filter = new IntentFilter(Intent.ACTION_BATTERY_CHANGED);
            context.registerReceiver(this, filter);
        }

        public void stopMonitoring(Context context) {
            // Unregister the BroadcastReceiver
            context.unregisterReceiver(this);
        }

        @Override
        public void onReceive(Context context, Intent intent) {
            if (Objects.equals(intent.getAction(), Intent.ACTION_BATTERY_CHANGED)) {
                // Get the current battery level and scale
                int level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, 0);
                int scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, 100);

                // Calculate the battery percentage as a float value between 0 and 1
                float batteryPercentage = (float) level / scale;

                // Get the charging state
                int chargingState = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1);
                boolean isCharging =
                        chargingState == BatteryManager.BATTERY_PLUGGED_AC
                                || chargingState == BatteryManager.BATTERY_PLUGGED_USB
                                || chargingState == BatteryManager.BATTERY_PLUGGED_WIRELESS;

                // Notify the listener with the current battery percentage and charging state
                if (listener != null) {
                    listener.onBatteryLevelChanged(batteryPercentage, isCharging);
                }
            }
        }
    }

    @Override
    public void onCreate(Bundle savedInstance) {
        super.onCreate(savedInstance);
        Log.d(TAG, "onCreate ALVRActivity");

        DisplayMetrics displayMetrics = new DisplayMetrics();
        getWindowManager().getDefaultDisplay().getMetrics(displayMetrics);
        int width = displayMetrics.widthPixels;
        int height = displayMetrics.heightPixels;

        // get supported refresh rates of the device (active rate first)
        Display display = getWindowManager().getDefaultDisplay();
        float[] refreshRates = getSupportedRefreshRates(display);
        targetRefreshRateHz = display.getRefreshRate();
        Log.i(TAG, "Active refresh rate: " + targetRefreshRateHz);

        // Options chosen on the Settings screen (InitActivity -> Settings).
        SharedPreferences appSettings = getSharedPreferences(SettingsActivity.PREFS, MODE_PRIVATE);
        enableARCore =
                appSettings.getBoolean(
                        SettingsActivity.KEY_ARCORE_ENABLED,
                        SettingsActivity.DEFAULT_ARCORE_ENABLED);
        Log.i(TAG, "ARCore enabled in settings: " + enableARCore);
        SharedPreferences uiSettings = getSharedPreferences("settings", MODE_PRIVATE);
        flatScreenEnabled = uiSettings.getBoolean("flat_screen_mode", false);
        flatScreenEye = uiSettings.getInt("flat_screen_eye", 0);

        pendingRecordAudioPrompt = !isRecordAudioEnabled();
        initializeNative(width, height, refreshRates, enableARCore);
        setFlatScreenModeNative(flatScreenEnabled);
        setFlatScreenEyeNative(flatScreenEye);
        setDisplayRotationNative(getDisplayRotation());
        setStreamFovScaleNative(
                appSettings.getFloat(
                        SettingsActivity.KEY_FOV_SCALE, SettingsActivity.DEFAULT_FOV_SCALE));
        setFloorModeNative(
                appSettings.getInt(
                        SettingsActivity.KEY_FLOOR_MODE, SettingsActivity.DEFAULT_FLOOR_MODE));

        setContentView(R.layout.activity_vr);
        glView = findViewById(R.id.surface_view);
        glView.setEGLContextClientVersion(3);
        Renderer renderer = new Renderer();
        glView.setRenderer(renderer);
        glView.setRenderMode(GLSurfaceView.RENDERMODE_CONTINUOUSLY);

        vrGestureDetector =
                new GestureDetector(
                        this,
                        new GestureDetector.SimpleOnGestureListener() {
                            @Override
                            public boolean onDown(@NonNull MotionEvent e) {
                                return true;
                            }

                            @Override
                            public boolean onDoubleTap(@NonNull MotionEvent e) {
                                togglePassthrough();
                                return true;
                            }
                        });
        glView.setOnTouchListener((v, event) -> vrGestureDetector.onTouchEvent(event));

        setImmersiveSticky();
        View decorView = getWindow().getDecorView();
        decorView.setOnSystemUiVisibilityChangeListener(
                (visibility) -> {
                    if ((visibility & View.SYSTEM_UI_FLAG_FULLSCREEN) == 0) {
                        setImmersiveSticky();
                    }
                });

        // Forces screen to max brightness.
        // get setting max_brightness boolean and set brightness to max if required
        SharedPreferences prefs = getSharedPreferences("settings", MODE_PRIVATE);
        if (prefs.getBoolean("max_brightness", true)) {
            WindowManager.LayoutParams layout = getWindow().getAttributes();
            layout.screenBrightness = 1.f;
            getWindow().setAttributes(layout);
        }

        // Prevents screen from dimming/locking.
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        applyTargetRefreshRate(targetRefreshRateHz);
    }

    @Override
    public void onBatteryLevelChanged(float batteryPercentage, boolean isPlugged) {
        sendBatteryLevel(batteryPercentage, isPlugged);
        Log.d(TAG, "Battery level changed: " + batteryPercentage + ", isPlugged in? :" + isPlugged);
    }

    @Override
    protected void onPause() {
        super.onPause();
        Log.d(TAG, "Pausing ALVR Activity");
        stopFallbackCamera();
        pauseNative();
        glView.onPause();
        bMonitor.stopMonitoring(this);
    }

    @Override
    protected void onResume() {
        super.onResume();
        Log.d(TAG, "Resuming ALVR Activity");

        if (VERSION.SDK_INT < VERSION_CODES.Q && !isReadExternalStorageEnabled()) {
            final String[] permissions = new String[] {Manifest.permission.READ_EXTERNAL_STORAGE};
            ActivityCompat.requestPermissions(this, permissions, PERMISSIONS_REQUEST_CODE);

            return;
        }

        if (!pendingRecordAudioPrompt) {
            requestOptionalCameraPermissionIfNeeded();
        }
        if (enableARCore && isCameraEnabled()) {
            enableARCoreNative();
        }
        setDisplayRotationNative(getDisplayRotation());

        glView.onResume();
        resumeNative();
        applyTargetRefreshRate(targetRefreshRateHz);
        bMonitor.startMonitoring(this);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        Log.d(TAG, "Destroying ALVR Activity");
        stopFallbackCamera();
        if (camera2Thread != null) {
            camera2Thread.quitSafely();
            camera2Thread = null;
            camera2Handler = null;
        }
        destroyNative();
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) {
            setImmersiveSticky();
        }
    }

    private class Renderer implements GLSurfaceView.Renderer {
        @Override
        public void onSurfaceCreated(GL10 gl10, EGLConfig eglConfig) {
            surfaceCreatedNative();
        }

        @Override
        public void onSurfaceChanged(GL10 gl10, int width, int height) {
            setDisplayRotationNative(getDisplayRotation());
            setScreenResolutionNative(width, height);
            runOnUiThread(() -> applyTargetRefreshRate(targetRefreshRateHz));
        }

        @Override
        public void onDrawFrame(GL10 gl10) {
            renderNative();
        }
    }

    // Called from activity_vr.xml
    public void closeSample(View view) {
        Log.d(TAG, "Leaving VR sample");
        finish();
    }

    // Called from activity_vr.xml
    public void showSettings(View view) {
        PopupMenu popup = new PopupMenu(this, view);
        MenuInflater inflater = popup.getMenuInflater();
        inflater.inflate(R.menu.settings_menu, popup.getMenu());

        MenuItem toggleBrightness = popup.getMenu().findItem(R.id.max_brightness_toggle);
        // get setting max_brightness boolean from settings
        SharedPreferences prefs = getSharedPreferences("settings", MODE_PRIVATE);
        boolean isChecked = prefs.getBoolean("max_brightness", true);
        toggleBrightness.setChecked(isChecked);

        MenuItem toggleRoomPeek = popup.getMenu().findItem(R.id.room_peek_toggle);
        if (toggleRoomPeek != null) {
            toggleRoomPeek.setChecked(passthroughEnabled);
        }
        MenuItem toggleFlatScreen = popup.getMenu().findItem(R.id.flat_screen_toggle);
        if (toggleFlatScreen != null) {
            toggleFlatScreen.setChecked(flatScreenEnabled);
        }
        MenuItem flatScreenEyeItem = popup.getMenu().findItem(R.id.flat_screen_eye);
        if (flatScreenEyeItem != null) {
            flatScreenEyeItem.setEnabled(flatScreenEnabled);
            flatScreenEyeItem.setTitle(
                    flatScreenEye == 1
                            ? R.string.flat_screen_eye_right
                            : R.string.flat_screen_eye_left);
        }

        popup.setOnMenuItemClickListener(this);
        popup.show();
    }

    @Override
    public boolean onMenuItemClick(MenuItem item) {
        if (item.getItemId() == R.id.switch_viewer) {
            switchViewerNative();
            return true;
        } else if (item.getItemId() == R.id.switch_server) {
            // remove alvr_server prefs
            SharedPreferences.Editor editor = getSharedPreferences("prefs", MODE_PRIVATE).edit();
            editor.remove("alvr_server");
            editor.apply();

            // start InitActivity and clear back history
            Intent intent = new Intent(this, InitActivity.class);
            intent.addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP);
            startActivity(intent);
        } else if (item.getItemId() == R.id.max_brightness_toggle) {
            // Save app setting boolean max_brightness == true
            item.setChecked(!item.isChecked());
            SharedPreferences.Editor editor = getSharedPreferences("settings", MODE_PRIVATE).edit();
            editor.putBoolean("max_brightness", item.isChecked());
            editor.apply();
            return true;
        } else if (item.getItemId() == R.id.room_peek_toggle) {
            togglePassthrough();
            return true;
        } else if (item.getItemId() == R.id.flat_screen_toggle) {
            flatScreenEnabled = !flatScreenEnabled;
            item.setChecked(flatScreenEnabled);
            getSharedPreferences("settings", MODE_PRIVATE)
                    .edit()
                    .putBoolean("flat_screen_mode", flatScreenEnabled)
                    .apply();
            setFlatScreenModeNative(flatScreenEnabled);
            return true;
        } else if (item.getItemId() == R.id.flat_screen_eye) {
            flatScreenEye = flatScreenEye == 0 ? 1 : 0;
            item.setTitle(
                    flatScreenEye == 1
                            ? R.string.flat_screen_eye_right
                            : R.string.flat_screen_eye_left);
            getSharedPreferences("settings", MODE_PRIVATE)
                    .edit()
                    .putInt("flat_screen_eye", flatScreenEye)
                    .apply();
            setFlatScreenEyeNative(flatScreenEye);
            return true;
        }
        return false;
    }

    @Override
    public boolean onKeyDown(int keyCode, KeyEvent event) {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            if (event.getRepeatCount() == 0) {
                volumeDownLongPressHandled = false;
                event.startTracking();
            }
            return true;
        }
        return super.onKeyDown(keyCode, event);
    }

    @Override
    public boolean onKeyLongPress(int keyCode, KeyEvent event) {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            volumeDownLongPressHandled = true;
            togglePassthrough();
            return true;
        }
        return super.onKeyLongPress(keyCode, event);
    }

    @Override
    public boolean onKeyUp(int keyCode, KeyEvent event) {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            if (!volumeDownLongPressHandled && !event.isCanceled()) {
                AudioManager audioManager = (AudioManager) getSystemService(Context.AUDIO_SERVICE);
                if (audioManager != null) {
                    audioManager.adjustSuggestedStreamVolume(
                            AudioManager.ADJUST_LOWER,
                            AudioManager.USE_DEFAULT_STREAM_TYPE,
                            AudioManager.FLAG_SHOW_UI);
                }
            }
            return true;
        }
        return super.onKeyUp(keyCode, event);
    }

    private int getDisplayRotation() {
        Display display = getWindowManager().getDefaultDisplay();
        return display != null ? display.getRotation() : 0;
    }

    private void togglePassthrough() {
        if (passthroughEnabled) {
            setPassthroughState(false);
            return;
        }
        if (!isCameraEnabled()) {
            pendingPassthroughAfterPermission = true;
            requestCameraPermissionForPassthrough();
            return;
        }
        if (enableARCore) {
            enableARCoreNative();
        }
        setPassthroughState(true);
    }

    private void setPassthroughState(boolean enabled) {
        passthroughEnabled = enabled;
        setPassthroughEnabledNative(enabled);
        if (!enabled) {
            stopFallbackCamera();
        } else if (!enableARCore) {
            synchronized (camera2Lock) {
                if (fallbackTextureId != 0) {
                    startFallbackCameraIfNeeded();
                }
            }
        }
        if (glView != null) {
            glView.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS);
        }
        Toast.makeText(
                        this,
                        enabled ? R.string.room_peek_on : R.string.room_peek_off,
                        Toast.LENGTH_SHORT)
                .show();
    }

    private boolean isReadExternalStorageEnabled() {
        return ActivityCompat.checkSelfPermission(this, Manifest.permission.READ_EXTERNAL_STORAGE)
                == PackageManager.PERMISSION_GRANTED;
    }

    private boolean isCameraEnabled() {
        return ActivityCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED;
    }

    private boolean isRecordAudioEnabled() {
        return ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                == PackageManager.PERMISSION_GRANTED;
    }

    private void requestOptionalCameraPermissionIfNeeded() {
        if (enableARCore && !isCameraEnabled() && !cameraPermissionRequested) {
            requestCameraPermissionForPassthrough();
        }
    }

    private void requestCameraPermissionForPassthrough() {
        cameraPermissionRequested = true;
        cameraRationaleBeforeRequest =
                ActivityCompat.shouldShowRequestPermissionRationale(
                        this, Manifest.permission.CAMERA);
        cameraPermissionRequestStartMs = SystemClock.elapsedRealtime();
        ActivityCompat.requestPermissions(
                this, new String[] {Manifest.permission.CAMERA}, CAMERA_PERMISSION_REQUEST_CODE);
    }

    @Override
    public void onRequestPermissionsResult(
            int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == PERMISSIONS_REQUEST_CODE && VERSION.SDK_INT < VERSION_CODES.Q) {
            if (!isReadExternalStorageEnabled()) {
                Toast.makeText(this, R.string.read_storage_permission, Toast.LENGTH_LONG).show();
                if (!ActivityCompat.shouldShowRequestPermissionRationale(
                        this, Manifest.permission.READ_EXTERNAL_STORAGE)) {
                    // Permission denied with checking "Do not ask again". Note that in Android R
                    // "Do not ask again" is not available anymore.
                    Intent intent = new Intent();
                    intent.setAction(Settings.ACTION_APPLICATION_DETAILS_SETTINGS);
                    intent.setData(Uri.fromParts("package", getPackageName(), null));
                    startActivity(intent);
                }
                finish();
            }
            return;
        }

        if (requestCode == CAMERA_PERMISSION_REQUEST_CODE) {
            if (isCameraEnabled()) {
                if (enableARCore) {
                    enableARCoreNative();
                }
                if (pendingPassthroughAfterPermission) {
                    pendingPassthroughAfterPermission = false;
                    setPassthroughState(true);
                }
            } else {
                Log.i(TAG, "Camera permission denied; using 3DoF tracking");
                if (pendingPassthroughAfterPermission) {
                    pendingPassthroughAfterPermission = false;
                    boolean permanentlyDenied =
                            !cameraRationaleBeforeRequest
                                    && !ActivityCompat.shouldShowRequestPermissionRationale(
                                            this, Manifest.permission.CAMERA)
                                    && (SystemClock.elapsedRealtime()
                                                    - cameraPermissionRequestStartMs)
                                            < 350;
                    Toast.makeText(
                                    this,
                                    permanentlyDenied
                                            ? R.string.room_peek_camera_denied_settings
                                            : R.string.room_peek_camera_permission,
                                    Toast.LENGTH_LONG)
                            .show();
                }
            }
            return;
        }

        pendingRecordAudioPrompt = false;
        if (!isRecordAudioEnabled()) {
            Log.i(TAG, "Microphone permission denied; continuing without VR mic");
        }
        requestOptionalCameraPermissionIfNeeded();
    }

    private void setImmersiveSticky() {
        getWindow()
                .getDecorView()
                .setSystemUiVisibility(
                        View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                                | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                                | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                                | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                                | View.SYSTEM_UI_FLAG_FULLSCREEN
                                | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY);
    }

    // Called from native when OS/driver caps refresh rate (e.g. MIUI 60 Hz camera lock).
    public void onRefreshRateCapped(float actualFps, float targetHz) {
        runOnUiThread(
                () ->
                        Toast.makeText(
                                        this,
                                        getString(
                                                R.string.refresh_rate_capped_arcore,
                                                Math.round(actualFps),
                                                Math.round(targetHz)),
                                        Toast.LENGTH_LONG)
                                .show());
    }

    // Called from native GL thread when Room-Peek runs in Camera2 fallback mode.
    public void setFallbackCameraTexture(int texId) {
        synchronized (camera2Lock) {
            fallbackTextureId = texId;
            fallbackHasFrame = false;
            fallbackFrameAvailable = false;
        }
        startFallbackCameraIfNeeded();
    }

    // Called from native GL thread to latch the newest Camera2 frame & transform matrix.
    public boolean updateFallbackCameraFrame(float[] outMatrix, int[] outParams) {
        synchronized (camera2Lock) {
            if (fallbackSurfaceTexture == null) {
                return false;
            }
            if (fallbackFrameAvailable) {
                try {
                    fallbackSurfaceTexture.updateTexImage();
                    fallbackSurfaceTexture.getTransformMatrix(fallbackTexMatrix);
                    fallbackFrameAvailable = false;
                    fallbackHasFrame = true;
                } catch (RuntimeException e) {
                    Log.w(TAG, "Failed updating fallback camera texture", e);
                    return false;
                }
            }
            if (!fallbackHasFrame) {
                return false;
            }
            System.arraycopy(fallbackTexMatrix, 0, outMatrix, 0, 16);
            outParams[0] = fallbackCamWidth;
            outParams[1] = fallbackCamHeight;
            outParams[2] = computeFallbackRelativeRotationDeg();
            return true;
        }
    }

    private int computeFallbackRelativeRotationDeg() {
        int displayDeg;
        switch (getDisplayRotation()) {
            case Surface.ROTATION_90:
                displayDeg = 90;
                break;
            case Surface.ROTATION_180:
                displayDeg = 180;
                break;
            case Surface.ROTATION_270:
                displayDeg = 270;
                break;
            default:
                displayDeg = 0;
                break;
        }
        // Camera2's SurfaceTexture coordinates are quarter-turned relative to ARCore's
        // display-space coordinates on the landscape Cardboard surface.
        return (fallbackSensorOrientation - displayDeg + 270 + 360) % 360;
    }

    private void ensureCamera2Handler() {
        if (camera2Thread == null) {
            camera2Thread = new HandlerThread("Camera2Passthrough");
            camera2Thread.start();
            camera2Handler = new Handler(camera2Thread.getLooper());
        }
    }

    private void startFallbackCameraIfNeeded() {
        if (!isCameraEnabled()) {
            return;
        }
        ensureCamera2Handler();
        camera2Handler.post(this::openFallbackCameraOnHandler);
    }

    private void openFallbackCameraOnHandler() {
        synchronized (camera2Lock) {
            if (!passthroughEnabled
                    || fallbackTextureId == 0
                    || fallbackCameraDevice != null
                    || fallbackCameraOpening) {
                return;
            }
            if (ActivityCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                    != PackageManager.PERMISSION_GRANTED) {
                return;
            }
            fallbackCameraOpening = true;
        }

        CameraManager manager = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
        if (manager == null) {
            synchronized (camera2Lock) {
                fallbackCameraOpening = false;
            }
            return;
        }

        try {
            String backCameraId = null;
            int sensorOrientation = 90;
            Size chosenSize = new Size(1280, 720);

            for (String id : manager.getCameraIdList()) {
                CameraCharacteristics chars = manager.getCameraCharacteristics(id);
                Integer facing = chars.get(CameraCharacteristics.LENS_FACING);
                if (facing == null || facing != CameraCharacteristics.LENS_FACING_BACK) {
                    continue;
                }
                backCameraId = id;
                Integer orient = chars.get(CameraCharacteristics.SENSOR_ORIENTATION);
                if (orient != null) {
                    sensorOrientation = orient;
                }
                StreamConfigurationMap map =
                        chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
                if (map != null) {
                    Size[] sizes = map.getOutputSizes(SurfaceTexture.class);
                    if (sizes != null && sizes.length > 0) {
                        Size best = null;
                        int bestPixels = 0;
                        for (Size s : sizes) {
                            if (s.getWidth() <= 1920 && s.getHeight() <= 1080) {
                                int pixels = s.getWidth() * s.getHeight();
                                if (pixels > bestPixels) {
                                    bestPixels = pixels;
                                    best = s;
                                }
                            }
                        }
                        chosenSize = best != null ? best : sizes[0];
                    }
                }
                break;
            }

            if (backCameraId == null) {
                Log.w(TAG, "No rear camera available for Room-Peek fallback");
                synchronized (camera2Lock) {
                    fallbackCameraOpening = false;
                }
                runOnUiThread(
                        () ->
                                Toast.makeText(
                                                this,
                                                R.string.room_peek_camera_unavailable,
                                                Toast.LENGTH_LONG)
                                        .show());
                return;
            }

            final int camW = chosenSize.getWidth();
            final int camH = chosenSize.getHeight();
            final int sensorOrient = sensorOrientation;

            manager.openCamera(
                    backCameraId,
                    new CameraDevice.StateCallback() {
                        @Override
                        public void onOpened(@NonNull CameraDevice camera) {
                            SurfaceTexture st;
                            Surface surface;
                            synchronized (camera2Lock) {
                                fallbackCameraOpening = false;
                                if (!passthroughEnabled || fallbackTextureId == 0) {
                                    camera.close();
                                    return;
                                }
                                fallbackCameraDevice = camera;
                                fallbackCamWidth = camW;
                                fallbackCamHeight = camH;
                                fallbackSensorOrientation = sensorOrient;
                                fallbackHasFrame = false;
                                fallbackFrameAvailable = false;

                                st = new SurfaceTexture(fallbackTextureId);
                                st.setDefaultBufferSize(camW, camH);
                                st.setOnFrameAvailableListener(
                                        unused -> {
                                            synchronized (camera2Lock) {
                                                fallbackFrameAvailable = true;
                                            }
                                        },
                                        camera2Handler);
                                surface = new Surface(st);
                                fallbackSurfaceTexture = st;
                                fallbackPreviewSurface = surface;
                            }

                            try {
                                CaptureRequest.Builder req =
                                        camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                                req.addTarget(surface);
                                req.set(
                                        CaptureRequest.CONTROL_AF_MODE,
                                        CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                                camera.createCaptureSession(
                                        Collections.singletonList(surface),
                                        new CameraCaptureSession.StateCallback() {
                                            @Override
                                            public void onConfigured(
                                                    @NonNull CameraCaptureSession session) {
                                                synchronized (camera2Lock) {
                                                    if (fallbackCameraDevice != camera
                                                            || !passthroughEnabled) {
                                                        session.close();
                                                        return;
                                                    }
                                                    fallbackCaptureSession = session;
                                                }
                                                try {
                                                    session.setRepeatingRequest(
                                                            req.build(), null, camera2Handler);
                                                    Log.i(
                                                            TAG,
                                                            "Camera2 fallback started: "
                                                                    + camW
                                                                    + "x"
                                                                    + camH
                                                                    + " sensor="
                                                                    + sensorOrient);
                                                } catch (CameraAccessException
                                                        | IllegalStateException e) {
                                                    Log.w(
                                                            TAG,
                                                            "Camera2 repeating request failed",
                                                            e);
                                                }
                                            }

                                            @Override
                                            public void onConfigureFailed(
                                                    @NonNull CameraCaptureSession session) {
                                                Log.w(TAG, "Camera2 session configure failed");
                                            }
                                        },
                                        camera2Handler);
                            } catch (CameraAccessException | IllegalStateException e) {
                                Log.w(TAG, "Camera2 capture session setup failed", e);
                                stopFallbackCamera();
                            }
                        }

                        @Override
                        public void onDisconnected(@NonNull CameraDevice camera) {
                            camera.close();
                            synchronized (camera2Lock) {
                                if (fallbackCameraDevice == camera) {
                                    fallbackCameraDevice = null;
                                }
                                fallbackCameraOpening = false;
                            }
                        }

                        @Override
                        public void onError(@NonNull CameraDevice camera, int error) {
                            Log.w(TAG, "Camera2 error: " + error);
                            camera.close();
                            synchronized (camera2Lock) {
                                if (fallbackCameraDevice == camera) {
                                    fallbackCameraDevice = null;
                                }
                                fallbackCameraOpening = false;
                            }
                        }
                    },
                    camera2Handler);
        } catch (CameraAccessException | SecurityException e) {
            Log.w(TAG, "Failed opening fallback rear camera", e);
            synchronized (camera2Lock) {
                fallbackCameraOpening = false;
            }
        }
    }

    private void stopFallbackCamera() {
        synchronized (camera2Lock) {
            fallbackCameraOpening = false;
            fallbackHasFrame = false;
            fallbackFrameAvailable = false;
            if (fallbackCaptureSession != null) {
                try {
                    fallbackCaptureSession.close();
                } catch (IllegalStateException ignored) {
                }
                fallbackCaptureSession = null;
            }
            if (fallbackCameraDevice != null) {
                fallbackCameraDevice.close();
                fallbackCameraDevice = null;
            }
            if (fallbackPreviewSurface != null) {
                fallbackPreviewSurface.release();
                fallbackPreviewSurface = null;
            }
            if (fallbackSurfaceTexture != null) {
                fallbackSurfaceTexture.release();
                fallbackSurfaceTexture = null;
            }
        }
    }

    // Called from native on ALVR_EVENT_STREAMING_STARTED
    public void setTargetRefreshRate(float refreshRateHz) {
        if (refreshRateHz > 0.0f) {
            runOnUiThread(() -> applyTargetRefreshRate(refreshRateHz));
        }
    }

    private void applyTargetRefreshRate(float refreshRateHz) {
        if (refreshRateHz <= 0.0f) {
            return;
        }
        targetRefreshRateHz = refreshRateHz;
        Display display = getWindowManager().getDefaultDisplay();
        if (display != null && VERSION.SDK_INT >= VERSION_CODES.M) {
            Display.Mode currentMode = display.getMode();
            Display.Mode bestMode = null;
            float bestDiff = Float.MAX_VALUE;
            for (Display.Mode mode : display.getSupportedModes()) {
                if (currentMode != null
                        && (mode.getPhysicalWidth() != currentMode.getPhysicalWidth()
                                || mode.getPhysicalHeight() != currentMode.getPhysicalHeight())) {
                    continue;
                }
                float diff = Math.abs(mode.getRefreshRate() - refreshRateHz);
                if (diff < bestDiff) {
                    bestDiff = diff;
                    bestMode = mode;
                }
            }
            if (bestMode != null) {
                WindowManager.LayoutParams layout = getWindow().getAttributes();
                if (layout.preferredDisplayModeId != bestMode.getModeId()) {
                    layout.preferredDisplayModeId = bestMode.getModeId();
                    getWindow().setAttributes(layout);
                    Log.i(
                            TAG,
                            "Requested display mode "
                                    + bestMode.getModeId()
                                    + " ("
                                    + bestMode.getRefreshRate()
                                    + " Hz for target "
                                    + refreshRateHz
                                    + " Hz)");
                }
            }
        }
        if (glView != null && VERSION.SDK_INT >= VERSION_CODES.R) {
            Surface surface = glView.getHolder().getSurface();
            if (surface != null && surface.isValid()) {
                if (VERSION.SDK_INT >= VERSION_CODES.S) {
                    surface.setFrameRate(
                            refreshRateHz,
                            Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE,
                            Surface.CHANGE_FRAME_RATE_ALWAYS);
                } else {
                    surface.setFrameRate(
                            refreshRateHz, Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE);
                }
            }
        }
    }

    private static float[] getSupportedRefreshRates(Display display) {
        List<Float> rates = new ArrayList<>();
        rates.add(display.getRefreshRate());
        if (VERSION.SDK_INT >= VERSION_CODES.M) {
            for (Display.Mode mode : display.getSupportedModes()) {
                float rate = mode.getRefreshRate();
                if (rate < 45.0f) {
                    continue;
                }
                boolean exists = false;
                for (float existing : rates) {
                    if (Math.abs(existing - rate) < 0.5f) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    rates.add(rate);
                }
            }
        }
        float[] out = new float[rates.size()];
        for (int i = 0; i < rates.size(); i++) {
            out[i] = rates.get(i);
        }
        return out;
    }

    private native void initializeNative(
            int screenWidth, int screenHeight, float[] refreshRates, boolean enableARCore);

    private native void setStreamFovScaleNative(float scale);

    private native void setFloorModeNative(int mode);

    private native boolean enableARCoreNative();

    private native void setPassthroughEnabledNative(boolean enabled);

    private native void setFlatScreenModeNative(boolean enabled);

    private native void setFlatScreenEyeNative(int eye);

    private native void setDisplayRotationNative(int rotation);

    private native void destroyNative();

    private native void resumeNative();

    private native void pauseNative();

    private native void surfaceCreatedNative();

    private native void setScreenResolutionNative(int width, int height);

    private native void renderNative();

    private native void switchViewerNative();

    private native void sendBatteryLevel(float level, boolean plugged);
}
