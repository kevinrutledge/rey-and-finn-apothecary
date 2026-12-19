import "@testing-library/jest-dom/vitest";

// Lightweight fake 2D context for jsdom so ShopCanvas renders cleanly with zero stderr noise.
Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
  configurable: true,
  value: () => ({
    imageSmoothingEnabled: false,
    fillStyle: "#000000",
    clearRect: () => {},
    drawImage: () => {},
    fillRect: () => {},
  }),
});
