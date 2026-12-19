const $ = (id) => document.getElementById(id);

function toast(message) {
    const el = $("toast");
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

        $("cameraPill").textContent = s.camera_online ? "CAMERA ONLINE" : "CAMERA OFFLINE";
        $("cameraPill").classList.toggle("online", !!s.camera_online);

        const hasPreview = !!s.camera_online || (s.grade && s.grade !== "WAITING") || (s.status || "").includes("RFID SCANNED");

        $("cameraPlaceholder").classList.toggle("hidden", hasPreview);
        $("videoFeed").style.visibility = hasPreview ? "visible" : "hidden";
    } catch (error) {
        console.error("Status refresh failed:", error);
    }
}

$("startCamera").addEventListener("click", () => postAction("/api/camera/start"));
$("stopCamera").addEventListener("click", () => postAction("/api/camera/stop"));
$("capture").addEventListener("click", () => postAction("/api/capture"));
$("retake").addEventListener("click", () => postAction("/api/retake"));
$("save").addEventListener("click", () => postAction("/api/save"));

$("imageUpload").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("image", file);
    await postAction("/api/upload", form);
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
