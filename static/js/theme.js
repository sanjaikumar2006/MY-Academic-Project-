(function () {
    function applyGlobalTheme() {
        const theme = localStorage.getItem('veltech_theme') || localStorage.getItem('theme') || 'dark';
        const isLight = theme === 'light';
        document.documentElement.classList.toggle('light-mode', isLight);
        if (document.body) {
            document.body.classList.toggle('light-mode', isLight);
        }
    }
    applyGlobalTheme();
    document.addEventListener('DOMContentLoaded', applyGlobalTheme);
})();
