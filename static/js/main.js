// Client-side Upload & Async Processing Control

document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('dropZone');
    const videoInput = document.getElementById('videoInput');
    const fileInfoSection = document.getElementById('fileInfoSection');
    const fileName = document.getElementById('fileName');
    const fileSize = document.getElementById('fileSize');
    const startProcessBtn = document.getElementById('startProcessBtn');
    const progressContainer = document.getElementById('progressContainer');
    const progressBar = document.getElementById('progressBar');
    const progressStatus = document.getElementById('progressStatus');
    const progressPercent = document.getElementById('progressPercent');
    const errorAlert = document.getElementById('errorAlert');
    const errorMessage = document.getElementById('errorMessage');

    if (!videoInput) return;

    // Highlight drag & drop area
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        }, false);
    });

    // Handle file selection
    videoInput.addEventListener('change', (e) => {
        if (videoInput.files.length > 0) {
            displaySelectedFile(videoInput.files[0]);
        }
    });

    function displaySelectedFile(file) {
        // Validate file size (100MB max)
        const maxMb = 100;
        const sizeMb = (file.size / (1024 * 1024)).toFixed(2);

        if (sizeMb > maxMb) {
            showError(`File size (${sizeMb} MB) exceeds maximum allowed limit of ${maxMb} MB.`);
            return;
        }

        hideError();
        fileName.textContent = file.name;
        fileSize.textContent = `${sizeMb} MB`;
        fileInfoSection.classList.remove('d-none');
    }

    // Handle asynchronous upload and preprocessing trigger
    startProcessBtn.addEventListener('click', async () => {
        if (!videoInput.files || videoInput.files.length === 0) {
            showError('Please select a video file first.');
            return;
        }

        const formData = new FormData();
        formData.append('video_file', videoInput.files[0]);

        // UI state update during processing
        startProcessBtn.disabled = true;
        startProcessBtn.innerHTML = `<span class="spinner-border spinner-border-sm me-2" role="status"></span> Processing...`;
        progressContainer.classList.remove('d-none');
        
        let percent = 10;
        updateProgress(percent, "Uploading video file...");

        const progressInterval = setInterval(() => {
            if (percent < 90) {
                percent += 15;
                let statusText = "Extracting frames with OpenCV...";
                if (percent > 40) statusText = "Detecting faces with MediaPipe...";
                if (percent > 70) statusText = "Demuxing audio & generating MFCCs...";
                updateProgress(percent, statusText);
            }
        }, 800);

        try {
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });

            clearInterval(progressInterval);

            const data = await response.json();

            if (response.ok && data.success) {
                updateProgress(100, "Preprocessing Complete! Redirecting...");
                setTimeout(() => {
                    window.location.href = data.redirect_url;
                }, 500);
            } else {
                showError(data.error || 'Pipeline execution failed.');
                resetBtn();
            }
        } catch (err) {
            clearInterval(progressInterval);
            showError('Network error or server unavailable.');
            resetBtn();
        }
    });

    function updateProgress(percent, text) {
        progressBar.style.width = `${percent}%`;
        progressPercent.textContent = `${percent}%`;
        progressStatus.textContent = text;
    }

    function showError(msg) {
        errorMessage.textContent = msg;
        errorAlert.classList.remove('d-none');
    }

    function hideError() {
        errorAlert.classList.add('d-none');
    }

    function resetBtn() {
        startProcessBtn.disabled = false;
        startProcessBtn.innerHTML = `<i class="fa-solid fa-gears me-1"></i> Run Phase 1 Preprocessing`;
        progressContainer.classList.add('d-none');
    }
});
