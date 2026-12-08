const galleryControls = document.querySelector(".gallery-controls");

const menu = document.querySelector("#site-menu");
const menuTrigger = document.querySelector(".menu-trigger");
const menuClose = document.querySelector(".menu-close");
const siteHeader = document.querySelector(".site-header");

if (siteHeader) {
	const updateHeader = () => {
		siteHeader.classList.toggle("header--is-sticked", window.scrollY > 30);
	};

	updateHeader();
	window.addEventListener("scroll", updateHeader, { passive: true });
}

const carousel = document.querySelector(".project-carousel");

if (carousel) {
	const viewport = carousel.querySelector(".project-viewport");
	const track = carousel.querySelector(".project-track");
	const slides = [...track.querySelectorAll(".project-card")];
	const previous = carousel.querySelector(".carousel-previous");
	const next = carousel.querySelector(".carousel-next");
	const status = document.querySelector(".gallery-status");
	const turnDuration = 900;
	let isTurning = false;

	const updateCarousel = () => {
		const firstSlide = slides[0];
		const gap = Number.parseFloat(getComputedStyle(track).columnGap) || 0;
		const step = firstSlide.getBoundingClientRect().width + gap;
		const firstIndex = Math.round(viewport.scrollLeft / step);
		const visibleCount = Math.max(1, Math.round(viewport.clientWidth / step));
		const lastIndex = Math.min(slides.length, firstIndex + visibleCount);

		previous.disabled = isTurning || viewport.scrollLeft <= 1;
		next.disabled = isTurning || viewport.scrollLeft + viewport.clientWidth >= viewport.scrollWidth - 1;
		status.textContent = `${String(firstIndex + 1).padStart(2, "0")} — ${String(lastIndex).padStart(2, "0")} / ${String(slides.length).padStart(2, "0")}`;
	};

	const moveCarousel = (direction) => {
		if (isTurning) return;

		const firstSlide = slides[0];
		const gap = Number.parseFloat(getComputedStyle(track).columnGap) || 0;
		const step = firstSlide.getBoundingClientRect().width + gap;
		const visibleCount = Math.max(1, Math.round(viewport.clientWidth / step));
		const currentIndex = Math.round(viewport.scrollLeft / step);
		const targetIndex = Math.max(0, Math.min(slides.length - visibleCount, currentIndex + direction * visibleCount));
		const targetScroll = targetIndex * step;

		if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
			viewport.scrollLeft = targetScroll;
			updateCarousel();
			return;
		}

		const turningIndex = direction > 0 ? currentIndex + visibleCount - 1 : currentIndex;
		const turningPage = slides[turningIndex];
		const sheet = document.createElement("div");
		const pageContent = turningPage.querySelector(".project-link").cloneNode(true);
		const viewportBounds = viewport.getBoundingClientRect();
		const carouselBounds = carousel.getBoundingClientRect();
		const pageWidth = turningPage.getBoundingClientRect().width;

		sheet.className = `page-turn-sheet ${direction > 0 ? "page-turn-forward" : "page-turn-backward"}`;
		sheet.setAttribute("aria-hidden", "true");
		sheet.style.left = `${viewportBounds.left - carouselBounds.left + (direction > 0 ? viewportBounds.width - pageWidth : 0)}px`;
		sheet.style.top = `${viewportBounds.top - carouselBounds.top}px`;
		sheet.style.width = `${pageWidth}px`;
		sheet.style.height = `${viewportBounds.height}px`;
		pageContent.className = "page-turn-content";
		pageContent.removeAttribute("href");
		pageContent.removeAttribute("aria-label");
		pageContent.querySelectorAll("img").forEach((image) => {
			image.alt = "";
			image.removeAttribute("loading");
		});
		sheet.append(pageContent);
		carousel.append(sheet);

		isTurning = true;
		updateCarousel();

		const revealSpread = () => {
			const previousScrollBehavior = viewport.style.scrollBehavior;
			viewport.style.scrollBehavior = "auto";
			viewport.scrollLeft = targetScroll;
			viewport.style.scrollBehavior = previousScrollBehavior;
			updateCarousel();
		};

		const revealTimer = window.setTimeout(() => {
			revealSpread();
		}, turnDuration / 2);

		sheet.addEventListener("animationend", () => {
			window.clearTimeout(revealTimer);
			revealSpread();
			sheet.remove();
			isTurning = false;
			updateCarousel();
		}, { once: true });
	};

	previous.addEventListener("click", () => moveCarousel(-1));
	next.addEventListener("click", () => moveCarousel(1));
	viewport.addEventListener("scroll", updateCarousel, { passive: true });
	window.addEventListener("resize", updateCarousel);
	updateCarousel();
}

if (menu && menuTrigger && menuClose) {
	const menuLinks = [...menu.querySelectorAll("a")];
	const focusable = [menuClose, ...menuLinks];

	const closeMenu = (restoreFocus = true) => {
		menu.hidden = true;
		menuTrigger.setAttribute("aria-expanded", "false");
		menuTrigger.setAttribute("aria-label", "Open navigation menu");
		document.body.classList.remove("menu-open");
		if (restoreFocus) menuTrigger.focus();
	};

	menuTrigger.addEventListener("click", () => {
		menu.hidden = false;
		menuTrigger.setAttribute("aria-expanded", "true");
		menuTrigger.setAttribute("aria-label", "Close navigation menu");
		document.body.classList.add("menu-open");
		menuClose.focus();
	});

	menuClose.addEventListener("click", closeMenu);
	menuLinks.forEach((link) => link.addEventListener("click", () => closeMenu(false)));

	menu.addEventListener("keydown", (event) => {
		if (event.key === "Escape") {
			closeMenu();
			return;
		}

		if (event.key !== "Tab") return;
		const first = focusable[0];
		const last = focusable[focusable.length - 1];

		if (event.shiftKey && document.activeElement === first) {
			event.preventDefault();
			last.focus();
		} else if (!event.shiftKey && document.activeElement === last) {
			event.preventDefault();
			first.focus();
		}
	});
}

if (galleryControls) {
	const gallery = document.querySelector(".project-grid");
	const cards = [...gallery.querySelectorAll(".project-card[data-category]")];
	const status = document.querySelector(".gallery-status");

	galleryControls.addEventListener("click", (event) => {
		const button = event.target.closest("[data-gallery-filter]");
		if (!button) return;

		galleryControls.querySelectorAll("[data-gallery-filter]").forEach((filterButton) => {
			filterButton.setAttribute("aria-pressed", String(filterButton === button));
		});

		const filter = button.dataset.galleryFilter;
		let visibleCount = 0;

		cards.forEach((card) => {
			const visible = filter === "all" || card.dataset.category === filter;
			card.hidden = !visible;
			if (visible) visibleCount += 1;
		});

		gallery.dataset.visibleCount = String(visibleCount);
		status.textContent = `Showing ${visibleCount} ${visibleCount === 1 ? "project" : "projects"}`;
	});
}

const wordControls = document.querySelector(".word-filter-controls");

if (wordControls) {
	const cues = [...document.querySelectorAll(".word-cue[data-polarity]")];
	const status = document.querySelector(".word-cue-status");

	wordControls.addEventListener("click", (event) => {
		const button = event.target.closest("[data-word-filter]");
		if (!button) return;

		wordControls.querySelectorAll("[data-word-filter]").forEach((filterButton) => {
			filterButton.setAttribute("aria-pressed", String(filterButton === button));
		});

		const filter = button.dataset.wordFilter;
		let visibleCount = 0;

		cues.forEach((cue) => {
			const visible = filter === "all" || cue.dataset.polarity === filter;
			cue.hidden = !visible;
			if (visible) visibleCount += 1;
		});

		status.textContent = `Showing ${visibleCount} ${visibleCount === 1 ? "cue" : "cues"}`;
	});
}
