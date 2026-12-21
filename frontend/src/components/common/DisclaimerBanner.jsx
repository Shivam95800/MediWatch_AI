import { DISCLAIMER_TEXT } from "../../utils/vitals.js";

export default function DisclaimerBanner() {
  return (
    <div className="disclaimer-banner" role="alert" data-testid="disclaimer-banner">
      <strong>Notice:</strong>
      <span>{DISCLAIMER_TEXT}</span>
    </div>
  );
}
