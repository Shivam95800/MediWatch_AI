import "@testing-library/jest-dom";

if (!window.URL.createObjectURL) {
  window.URL.createObjectURL = () => "";
}
