import React from 'react';

interface ClinSynthLogoProps {
  size?: number;
  className?: string;
}

/**
 * Custom vector emblem for ClinSynth:
 * Combines a central clinical cross with four interconnected Google-colored
 * multi-agent synthesis nodes (#4285F4, #EA4335, #FBBC04, #34A853).
 */
export const ClinSynthLogo: React.FC<ClinSynthLogoProps> = ({ size = 32, className = '' }) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className={`shrink-0 ${className}`}
    >
      {/* Clean clinical white emblem tile with crisp border */}
      <rect x="1" y="1" width="38" height="38" rx="10" fill="#FFFFFF" stroke="#C2D7FA" strokeWidth="1.5" />

      {/* Multi-agent synthesis lattice links */}
      <line x1="10.5" y1="10.5" x2="20" y2="20" stroke="#4285F4" strokeWidth="1.6" strokeLinecap="round" opacity="0.65" />
      <line x1="29.5" y1="10.5" x2="20" y2="20" stroke="#EA4335" strokeWidth="1.6" strokeLinecap="round" opacity="0.65" />
      <line x1="10.5" y1="29.5" x2="20" y2="20" stroke="#FBBC04" strokeWidth="1.6" strokeLinecap="round" opacity="0.75" />
      <line x1="29.5" y1="29.5" x2="20" y2="20" stroke="#34A853" strokeWidth="1.6" strokeLinecap="round" opacity="0.65" />

      {/* Outer orbital ring connecting the 4 specialist agents */}
      <circle cx="20" cy="20" r="13.4" stroke="#DADCE0" strokeWidth="1.1" strokeDasharray="2.5 2.5" />

      {/* Central Clinical Medical Cross */}
      <path
        d="M17.5 12.5C17.5 11.9477 17.9477 11.5 18.5 11.5H21.5C22.0523 11.5 22.5 11.9477 22.5 12.5V17.5H27.5C28.0523 17.5 28.5 17.9477 28.5 18.5V21.5C28.5 22.0523 28.0523 22.5 27.5 22.5H22.5V27.5C22.5 28.0523 22.0523 28.5 21.5 28.5H18.5C17.9477 28.5 17.5 28.0523 17.5 27.5V22.5H12.5C11.9477 22.5 11.5 22.0523 11.5 21.5V18.5C11.5 17.9477 11.9477 17.5 12.5 17.5H17.5V12.5Z"
        fill="#1A73E8"
      />
      <circle cx="20" cy="20" r="2.1" fill="#FFFFFF" />

      {/* 4 Google-Colored Multi-Agent Nodes */}
      <circle cx="10.5" cy="10.5" r="3" fill="#4285F4" stroke="#FFFFFF" strokeWidth="1" />
      <circle cx="29.5" cy="10.5" r="3" fill="#EA4335" stroke="#FFFFFF" strokeWidth="1" />
      <circle cx="10.5" cy="29.5" r="3" fill="#FBBC04" stroke="#FFFFFF" strokeWidth="1" />
      <circle cx="29.5" cy="29.5" r="3" fill="#34A853" stroke="#FFFFFF" strokeWidth="1" />
    </svg>
  );
};
