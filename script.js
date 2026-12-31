
const $ = (id) => document.getElementById(id);

let browserCameraStream = null;
let browserCameraActive = false;

function toast(message) {
    const el = $("toast");
    if (!el) {
        console.log(message);
        return;
    }
    el.textContent = message;
    el.classList.add("show");
    clearTimeout(window.toastTimer);
    window.toastTimer = setTimeout(() => el.classList.remove("show"), 3500);
}

async function postAction(url, body = null) {
    try {
        const options = { method: "POST" };
        if (body) options.body = body;
        const response = await fetch(url, options);
        const data = await response.json();
        toast(data.message || (data.ok ? "Done." : "Action failed."));
        if (!response.ok || !data.ok) console.warn(data.message);
        await refreshStatus();
        return data;
    } catch (error) {
        toast("Connection error: " + error.message);
        return null;
    }
}

// Use the browser webcam, not OpenCV's camera on the Render server.
function ensureBrowserVideoElement() {
    let video = $("videoFeed");
    if (!video) {
        toast("Cannot find the video output element (videoFeed) in the GUI.");
        return null;
    }

    if (video.tagName.toLowerCase() !== "video") {
        const replacement = document.createElement("video");
        replacement.id = video.id;
        replacement.className = video.className;
        replacement.style.cssText = video.style.cssText;
        replacement.setAttribute("playsinline", "");
        replacement.setAttribute("autoplay", "");
        replacement.setAttribute("muted", "");
        video.replaceWith(replacement);
        video = replacement;
    }

    video.autoplay = true;
    video.muted = true;
    video.playsInline = true;
    video.setAttribute("playsinline", "");
    return video;
}

async function startBrowserCamera() {
    if (browserCameraActive && browserCameraStream) {
        toast("Camera is already running.");
        return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        toast("Camera access is not supported. Open the website using HTTPS in a modern browser.");
        return;
    }

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user" },
            audio: false
        });

        const video = ensureBrowserVideoElement();
        if (!video) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }

        browserCameraStream = stream;
        video.srcObject = stream;
        await video.play();

        browserCameraActive = true;
        const placeholder = $("cameraPlaceholder");
        if (placeholder) placeholder.classList.add("hidden");
        video.style.visibility = "visible";

        const pill = $("cameraPill");
        if (pill) {
            pill.textContent = "CAMERA ONLINE";
            pill.classList.add("online");
        }

        toast("Camera started.");
    } catch (error) {
        console.error("Browser camera start failed:", error);
        toast("Cannot start camera: " + error.message + ". Allow camera permission in your browser.");
    }
}

function stopBrowserCamera() {
    if (browserCameraStream) {
        browserCameraStream.getTracks().forEach(track => track.stop());
        browserCameraStream = null;
    }

    const video = $("videoFeed");
    if (video && video.tagName.toLowerCase() === "video") {
        video.pause();
        video.srcObject = null;
        video.style.visibility = "hidden";
    }

    browserCameraActive = false;

    const placeholder = $("cameraPlaceholder");
    if (placeholder) placeholder.classList.remove("hidden");

    const pill = $("cameraPill");
    if (pill) {
        pill.textContent = "CAMERA OFFLINE";
        pill.classList.remove("online");
    }

    toast("Camera stopped.");
}

async function sendImageForInspection(blob, filename = "camera_capture.jpg") {
    const form = new FormData();
    form.append("image", blob, filename);

    try {
        const response = await fetch("/api/upload", {
            method: "POST",
            body: form
        });
        const data = await response.json();
        toast(data.message || (data.ok ? "Inspection completed." : "Upload failed."));
        if (!response.ok || !data.ok) console.warn(data.message);
        await refreshStatus();
        return data;
    } catch (error) {
        toast("Upload/inspection error: " + error.message);
        console.error(error);
        return null;
    }
}

async function captureBrowserCamera() {
    const video = $("videoFeed");
    if (!browserCameraActive || !video || !video.videoWidth || !video.videoHeight) {
        toast("Start the camera first and wait for the video to appear.");
        return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(async (blob) => {
        if (!blob) {
            toast("Could not capture an image from the camera.");
            return;
        }
        await sendImageForInspection(blob, "camera_capture.jpg");
    }, "image/jpeg", 0.92);
}

async function refreshStatus() {
    try {
        const response = await fetch("/api/status", { cache: "no-store" });
        const s = await response.json();

        $("studentName").textContent = s.student || "WAITING FOR SCAN...";
        const pendingUid = s.pending_uid || "";
        $("registrationUid").textContent = pendingUid || "No new card detected";
        $("registrationName").disabled = !pendingUid;
        $("registerStudent").disabled = !pendingUid;
        $("registrationPrompt").textContent = pendingUid
            ? "New card detected. Enter the student's name to register."
            : "Scan an unregistered matric card to register it.";
        $("gradeValue").textContent = s.grade || "WAITING";
        $("defectCount").textContent = s.defect_count ?? 0;
        $("largestRatio").textContent = s.largest_ratio || "0.0%";
        $("concentrated").textContent = s.concentrated || "-";
        $("reason").textContent = s.reason || "-";
        $("systemStatus").textContent = s.status || "SYSTEM STANDBY";

        $("ratioPoints").textContent = `${s.ratio_points ?? 0}/5`;
        $("countPoints").textContent = `${s.count_points ?? 0}/5`;
        $("concentrationPoints").textContent = `${s.concentration_points ?? 0}/5`;
        $("totalPoints").textContent = `Total Score: ${s.total_points ?? 0}/15`;
        $("percentageValue").textContent = `${Number(s.percentage ?? 0).toFixed(1)}%`;
        $("minimumDistance").textContent = s.minimum_distance == null ? "N/A" : `${s.minimum_distance} px`;

        const panel = $("gradePanel");
        panel.classList.remove("grade-1", "grade-2", "grade-3", "grade-4", "grade-5", "error");
        const match = (s.grade || "").match(/GRADE\s+([1-5])/i);
        if (match) {
            const number = match[1];
            panel.classList.add(`grade-${number}`);
            const descriptions = { "1": "Poor", "2": "Fair", "3": "Good", "4": "Very Good", "5": "Excellent" };
            $("gradeCaption").textContent = descriptions[number];
        } else if ((s.grade || "").toUpperCase() === "ERROR") {
            panel.classList.add("error");
            $("gradeCaption").textContent = "Inspection error";
        } else {
            $("gradeCaption").textContent = "Awaiting inspection";
        }

        const ratio = parseFloat((s.largest_ratio || "0").replace("%", "")) || 0;
        $("ratioFill").style.width = Math.min((ratio / 15) * 100, 100) + "%";
        $("ratioFill").style.background = ratio >= 15 ? "#f05252" : "#3b91f5";

        // Keep camera status controlled by the browser camera state.
        $("cameraPill").textContent = browserCameraActive ? "CAMERA ONLINE" : "CAMERA OFFLINE";
        $("cameraPill").classList.toggle("online", browserCameraActive);

        const hasPreview = browserCameraActive || (s.grade && s.grade !== "WAITING");
        $("cameraPlaceholder").classList.toggle("hidden", hasPreview);
        const video = $("videoFeed");
        if (video) video.style.visibility = hasPreview ? "visible" : "hidden";
    } catch (error) {
        console.error("Status refresh failed:", error);
    }
}

$("startCamera").addEventListener("click", startBrowserCamera);
$("stopCamera").addEventListener("click", stopBrowserCamera);
$("capture").addEventListener("click", captureBrowserCamera);
$("retake").addEventListener("click", () => postAction("/api/retake"));
$("save").addEventListener("click", () => postAction("/api/save"));

$("imageUpload").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    await sendImageForInspection(file, file.name);
    event.target.value = "";
});

refreshStatus();
setInterval(refreshStatus, 1000);

$("registerStudent").addEventListener("click", async () => {
    const uid = $("registrationUid").textContent.trim();
    const name = $("registrationName").value.trim();
    if (!uid || uid === "No new card detected" || !name) {
        toast("Scan a new card and enter the student's name first.");
        return;
    }
    try {
        const response = await fetch("/api/students/register", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ uid, name })
        });
        const data = await response.json();
        toast(data.message || "Registration request completed.");
        if (response.ok && data.ok) {
            $("registrationName").value = "";
            await refreshStatus();
        }
    } catch (error) {
        toast("Registration failed: " + error.message);
    }
});
