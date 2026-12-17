// Fade animation
window.addEventListener("load", () => {
    document.body.style.opacity = "1";
});

// Loading effect
const form = document.querySelector("form");

if (form) {

    form.addEventListener("submit", () => {

        const button = form.querySelector("button");

        button.innerHTML =
        '<span class="spinner-border spinner-border-sm"></span> Analyzing...';

        button.disabled = true;

    });

}

// Hover effect
const cards = document.querySelectorAll(".glass-card");

cards.forEach(card => {

    card.addEventListener("mouseenter", () => {

        card.style.transform = "translateY(-8px)";

    });

    card.addEventListener("mouseleave", () => {

        card.style.transform = "translateY(0px)";

    });

});