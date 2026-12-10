const idle = "Your browser may send audio to its speech service.";
const unavailable = "Dictation is unavailable. You can still type.";
const errors = {
    "not-allowed": "Microphone permission was denied. You can still type.",
    "service-not-allowed": unavailable,
    "audio-capture": "No microphone was available. You can still type.",
    "no-speech": "No speech was detected. Try again or type.",
    "network": "The browser speech service is unavailable. You can still type.",
};

export default function render({ parentElement, data, setTriggerValue }) {
    const start = parentElement.querySelector(".start");
    const stop = parentElement.querySelector(".stop");
    const cancel = parentElement.querySelector(".cancel");
    const status = parentElement.querySelector(".status");
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    let active;
    let deadline;
    let transcript = "";

    function show(message, phase = "idle") {
        start.hidden = phase !== "idle" || !SpeechRecognition || !window.isSecureContext;
        stop.hidden = phase !== "recording";
        cancel.hidden = phase === "idle";
        status.textContent = message;
    }

    function reset(message, abort = false) {
        clearTimeout(deadline);
        const recognition = active;
        active = undefined;
        transcript = "";
        if (abort && recognition) recognition.abort();
        show(message);
    }

    function transcribing(recognition) {
        clearTimeout(deadline);
        show("Transcribing…", "processing");
        deadline = setTimeout(() => {
            if (active === recognition) reset(unavailable, true);
        }, 10_000);
    }

    stop.onclick = () => {
        if (!active) return;
        transcribing(active);
        active.stop();
    };
    cancel.onclick = () => {
        reset("Dictation canceled. " + idle, true);
        start.focus();
    };
    start.onclick = () => {
        if (active) return;
        try {
            const recognition = new SpeechRecognition();
            active = recognition;
            recognition.lang = navigator.language || "en-US";
            recognition.continuous = true;
            recognition.onstart = () => {
                if (active !== recognition) return;
                clearTimeout(deadline);
                show("Recording…", "recording");
                stop.focus();
                deadline = setTimeout(() => stop.click(), 45_000);
            };
            recognition.onaudioend = () => {
                if (active === recognition) transcribing(recognition);
            };
            recognition.onresult = (event) => {
                if (active !== recognition) return;
                transcript = Array.from(event.results)
                    .filter(result => result.isFinal)
                    .map(result => result[0].transcript.trim())
                    .join(" ").slice(0, data.maxLength);
                if (transcript.length >= data.maxLength && !stop.hidden) stop.click();
            };
            recognition.onerror = (event) => {
                if (active === recognition) reset(errors[event.error] || unavailable, true);
            };
            recognition.onend = () => {
                if (active !== recognition) return;
                const composer = document.querySelector(`.st-key-${data.composerKey} textarea`);
                const spoken = transcript.trim();
                if (!spoken || !composer) {
                    reset(spoken ? unavailable : errors["no-speech"]);
                    return;
                }
                const typed = composer.value.trimEnd();
                const draft = (typed ? `${typed} ${spoken}` : spoken).slice(0, data.maxLength);
                reset("Review and edit your draft before sending.");
                if (draft !== typed) {
                    composer.focus();
                    setTriggerValue("draft", draft);
                } else {
                    show("The message is full. Shorten it to add more text.");
                }
            };
            show("Waiting for your microphone…", "starting");
            cancel.focus();
            deadline = setTimeout(() => reset(unavailable, true), 20_000);
            recognition.start();
        } catch {
            reset(unavailable, true);
        }
    };

    show(SpeechRecognition && window.isSecureContext ? idle : unavailable);
    return () => {
        reset(idle, true);
        start.onclick = stop.onclick = cancel.onclick = null;
    };
}
