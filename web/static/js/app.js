const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const fileInfo = document.getElementById('file-info');
const analyzeBtn = document.getElementById('analyze-btn');
const btnSpinner = document.getElementById('btn-spinner');
const btnText = document.querySelector('.btn-text');

// Results elements
const resultsCard = document.getElementById('results-card');
const statusBanner = document.getElementById('status-banner');
const safetyAlert = document.getElementById('safety-alert');

const videoProgress = document.getElementById('video-progress');
const audioProgress = document.getElementById('audio-progress');
const videoConfText = document.getElementById('video-conf-text');
const audioConfText = document.getElementById('audio-conf-text');
const overallConfText = document.getElementById('overall-conf-text');

const videoStatus = document.getElementById('video-status');
const audioStatus = document.getElementById('audio-status');

let selectedFile = null;

// Handle Drag and Drop
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-active');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-active');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-active');

    if (e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        handleFileSelect();
    }
});

fileInput.addEventListener('change', handleFileSelect);

function handleFileSelect() {
    if (fileInput.files.length > 0) {
        selectedFile = fileInput.files[0];
        fileInfo.innerHTML = `<strong>Selected:</strong> ${selectedFile.name} <em>(${(selectedFile.size / 1024 / 1024).toFixed(2)} MB)</em>`;
        analyzeBtn.disabled = false;

        // Reset UI
        safetyAlert.classList.add('hidden');
        resultsCard.classList.add('disabled');
        statusBanner.textContent = "AWAITING ANALYSIS";
        statusBanner.className = "status-banner status-pending";
        videoProgress.style.width = '0%';
        audioProgress.style.width = '0%';
        videoConfText.textContent = '0%';
        audioConfText.textContent = '0%';
        videoStatus.textContent = '--';
        audioStatus.textContent = '--';
        overallConfText.textContent = '0.00';
    }
}

// Handle Inference API call
analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    // UI Loading state
    analyzeBtn.disabled = true;
    btnSpinner.style.display = 'block';
    btnText.textContent = 'Extracting Sequences...';
    statusBanner.textContent = 'FORWARD PASS IN PROGRESS...';
    statusBanner.className = "status-banner status-pending";
    resultsCard.classList.remove('disabled');

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`Server returned ${response.status}`);
        }

        const data = await response.json();
        btnText.textContent = 'Analysis Complete';
        updateResultsUI(data);

        // Optional: Refresh page after 5 secs to see history table update
        setTimeout(() => location.reload(), 5000);

    } catch (error) {
        alert("Error analyzing media: " + error.message);
        statusBanner.textContent = 'ANALYSIS FAILED';
        btnText.textContent = 'Analyze Media';
    } finally {
        analyzeBtn.disabled = false;
        btnSpinner.style.display = 'none';
        btnText.textContent = 'Analyze Media';
    }
});

function updateResultsUI(data) {
    // Determine overall confidence
    const overallConfPercent = (data.overall_confidence * 100).toFixed(1);
    overallConfText.textContent = `${overallConfPercent}%`;

    // Process Video Modality
    const vConf = (data.video_confidence * 100).toFixed(1);
    videoConfText.textContent = `${vConf}% Confidence`;
    videoProgress.style.width = `${vConf}%`;

    // Determine video sub-status based on DDformer class (FAKE_VIDEO or FAKE_BOTH)
    if (data.status === 'FAKE_VIDEO' || data.status === 'FAKE_BOTH') {
        videoStatus.textContent = 'MANIPULATED';
        videoProgress.style.backgroundColor = 'var(--danger)';
    } else {
        videoStatus.textContent = 'AUTHENTIC';
        videoProgress.style.backgroundColor = 'var(--success)';
    }

    // Process Audio Modality
    const aConf = (data.audio_confidence * 100).toFixed(1);
    audioConfText.textContent = `${aConf}% Confidence`;
    audioProgress.style.width = `${aConf}%`;

    // Determine audio sub-status based on DDformer class (FAKE_AUDIO or FAKE_BOTH)
    if (data.status === 'FAKE_AUDIO' || data.status === 'FAKE_BOTH') {
        audioStatus.textContent = 'MANIPULATED';
        audioProgress.style.backgroundColor = 'var(--danger)';
    } else {
        audioStatus.textContent = 'AUTHENTIC';
        audioProgress.style.backgroundColor = 'var(--success)';
    }

    // Update Banner and Safety Alert
    if (data.status === 'REAL') {
        statusBanner.textContent = 'AUTHENTIC MEDIA - NO TAMPERING DETECTED';
        statusBanner.className = "status-banner status-real";
        safetyAlert.classList.add('hidden');
    } else {
        statusBanner.textContent = `DEEPFAKE DETECTED [${data.status.replace('_', ' ')}]`;
        statusBanner.className = "status-banner status-fake";
        safetyAlert.classList.remove('hidden');

        // Add a slight delay for the alert animation to pop
        setTimeout(() => {
            safetyAlert.classList.add('alert-pulse');
        }, 100);
    }
}
