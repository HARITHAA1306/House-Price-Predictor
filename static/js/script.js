// script.js
// Handles: prediction form validation + submission, reset, and
// history page delete/clear actions. Vanilla JS, no framework needed.

document.addEventListener("DOMContentLoaded", () => {
    setupPredictForm();
    setupHistoryActions();
});

function setupPredictForm() {
    const form = document.getElementById("predict-form");
    if (!form) return; // not on the predict page

    const resetBtn = document.getElementById("reset-btn");
    const resultCard = document.getElementById("result-card");
    const generalError = document.getElementById("general-error");
    const predictBtn = document.getElementById("predict-btn");
    const btnText = document.getElementById("predict-btn-text");
    const spinner = document.getElementById("predict-spinner");

    const fields = ["area", "bedrooms", "bathrooms", "floors", "parking", "house_age", "location"];

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        clearErrors();
        generalError.classList.add("hidden");
        resultCard.classList.add("hidden");

        const values = {};
        fields.forEach(f => values[f] = document.getElementById(f).value.trim());

        const validationError = validateClientSide(values);
        if (validationError) {
            return; // field-level errors already shown by validateClientSide
        }

        setLoading(true);
        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(values)
            });
            const data = await response.json();

            if (!response.ok || !data.success) {
                showGeneralError(data.error || "Something went wrong. Please try again.");
                return;
            }

            showResult(data);
        } catch (err) {
            showGeneralError("Could not reach the server. Please check your connection and try again.");
        } finally {
            setLoading(false);
        }
    });

    resetBtn.addEventListener("click", () => {
        form.reset();
        clearErrors();
        generalError.classList.add("hidden");
        resultCard.classList.add("hidden");
    });

    function validateClientSide(values) {
        let hasError = false;
        const numericBounds = {
            area: [100, 20000], bedrooms: [1, 15], bathrooms: [1, 15],
            floors: [1, 10], parking: [0, 10], house_age: [0, 150]
        };

        Object.entries(numericBounds).forEach(([field, [min, max]]) => {
            const val = Number(values[field]);
            const input = document.getElementById(field);
            if (values[field] === "" || Number.isNaN(val)) {
                setFieldError(field, "This field is required.");
                input.classList.add("invalid");
                hasError = true;
            } else if (val < min || val > max) {
                setFieldError(field, `Must be between ${min} and ${max}.`);
                input.classList.add("invalid");
                hasError = true;
            } else {
                input.classList.remove("invalid");
            }
        });

        const locationInput = document.getElementById("location");
        if (!values.location) {
            setFieldError("location", "Please select a location.");
            locationInput.classList.add("invalid");
            hasError = true;
        } else {
            locationInput.classList.remove("invalid");
        }

        return hasError;
    }

    function setFieldError(field, message) {
        const el = document.getElementById(`error-${field}`);
        if (el) el.textContent = message;
    }

    function clearErrors() {
        fields.forEach(f => {
            setFieldError(f, "");
            document.getElementById(f).classList.remove("invalid");
        });
    }

    function showGeneralError(message) {
        generalError.textContent = "⚠ " + message;
        generalError.classList.remove("hidden");
    }

    function showResult(data) {
        document.getElementById("result-price").textContent = data.predicted_price_display;
        document.getElementById("result-range").textContent = "Estimated range: " + data.price_range_display;
        document.getElementById("result-note").textContent =
            `Model used: ${data.model_used}. ${data.typical_error_margin}`;
        const warningEl = document.getElementById("result-warning");
        if (data.unknown_location_warning) {
            warningEl.textContent = "⚠ " + data.unknown_location_warning;
            warningEl.classList.remove("hidden");
        } else {
            warningEl.textContent = "";
        }
        resultCard.classList.remove("hidden");
        resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    function setLoading(isLoading) {
        predictBtn.disabled = isLoading;
        spinner.classList.toggle("hidden", !isLoading);
        btnText.textContent = isLoading ? "Predicting..." : "Predict Price";
    }
}

function setupHistoryActions() {
    const clearBtn = document.getElementById("clear-history-btn");
    if (clearBtn) {
        clearBtn.addEventListener("click", async () => {
            if (!confirm("Clear ALL prediction history? This cannot be undone.")) return;
            const res = await fetch("/history/clear", { method: "POST" });
            const data = await res.json();
            if (data.success) window.location.reload();
        });
    }

    document.querySelectorAll(".delete-row-btn").forEach(btn => {
        btn.addEventListener("click", async () => {
            const id = btn.getAttribute("data-id");
            if (!confirm(`Delete prediction #${id}?`)) return;
            const res = await fetch(`/history/delete/${id}`, { method: "POST" });
            const data = await res.json();
            if (data.success) {
                const row = document.getElementById(`row-${id}`);
                if (row) row.remove();
            }
        });
    });
}
