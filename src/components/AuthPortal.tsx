import React, { useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  Building2,
  Layers,
  LogIn,
  Mail,
  Network,
  ScanSearch,
  ShieldCheck,
  User,
  UserPlus,
} from 'lucide-react';
import { AboutPlatform } from './AboutPlatform';
import { ClinSynthLogo } from './ClinSynthLogo';

export interface UserWorkspaceProfile {
  name: string;
  email: string;
  organization: string;
  mode: 'login' | 'signup';
}

interface AuthPortalProps {
  onEnterWorkspace: (profile: UserWorkspaceProfile) => void;
}

export const AuthPortal: React.FC<AuthPortalProps> = ({ onEnterWorkspace }) => {
  const [authMode, setAuthMode] = useState<'login' | 'signup'>('login');
  const [viewingAbout, setViewingAbout] = useState<boolean>(false);

  const [name, setName] = useState<string>('');
  const [email, setEmail] = useState<string>('');
  const [organization, setOrganization] = useState<string>('Clinical Data Science');

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmedEmail = email.trim() || 'researcher@medical-synth.ai';
    const derivedName =
      name.trim() ||
      trimmedEmail
        .split('@')[0]
        .replace(/[._-]+/g, ' ')
        .replace(/\b\w/g, (c) => c.toUpperCase()) ||
      'Clinical Researcher';

    onEnterWorkspace({
      name: derivedName,
      email: trimmedEmail,
      organization: organization.trim() || 'Clinical Data Science',
      mode: authMode,
    });
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8F9FA] text-[#202124]">
      {/* Google-Colored Header Extended Down to the Bottom Divider Line */}
      <header className="border-b border-[#BDC1C6] bg-[linear-gradient(90deg,#D2E3FC_0%,#FAD2CF_34%,#FEEFC3_67%,#CEEAD6_100%)]">
        <div className="grid grid-cols-4 h-1.5">
          <div className="bg-[#4285F4]" />
          <div className="bg-[#EA4335]" />
          <div className="bg-[#FBBC04]" />
          <div className="bg-[#34A853]" />
        </div>

        {/* Strict 3-Zone Top Bar Contract */}
        <div className="px-6 py-3 flex items-center justify-between gap-8">
          <a
            href="#home"
            onClick={(e) => {
              e.preventDefault();
              setViewingAbout(false);
            }}
            className="inline-flex items-center gap-2.5 text-lg font-bold tracking-tight text-[#202124] whitespace-nowrap shrink-0"
          >
            <ClinSynthLogo size={32} />
            <span>ClinSynth</span>
          </a>

          <nav className="flex items-center gap-6 text-sm font-medium">
            <button
              type="button"
              onClick={() => {
                setViewingAbout(false);
                setAuthMode('login');
              }}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                !viewingAbout && authMode === 'login'
                  ? 'border-[#174EA6] text-[#174EA6] font-bold'
                  : 'border-transparent text-[#3C4043] hover:text-[#202124]'
              }`}
            >
              Log In
            </button>
            <button
              type="button"
              onClick={() => {
                setViewingAbout(false);
                setAuthMode('signup');
              }}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                !viewingAbout && authMode === 'signup'
                  ? 'border-[#174EA6] text-[#174EA6] font-bold'
                  : 'border-transparent text-[#3C4043] hover:text-[#202124]'
              }`}
            >
              Sign Up
            </button>
            <button
              type="button"
              onClick={() => setViewingAbout(true)}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                viewingAbout
                  ? 'border-[#174EA6] text-[#174EA6] font-bold'
                  : 'border-transparent text-[#3C4043] hover:text-[#202124]'
              }`}
            >
              About Platform
            </button>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={() =>
                onEnterWorkspace({
                  name: 'Guest Researcher',
                  email: 'guest@clinsynth.ai',
                  organization: 'ClinSynth Workspace',
                  mode: 'login',
                })
              }
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#1A73E8] rounded-lg hover:bg-[#1557B0] shadow-xs transition-colors whitespace-nowrap shrink-0"
            >
              Enter Workspace
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-10 lg:py-14">
        {viewingAbout ? (
          <AboutPlatform
            isSignedIn={false}
            onPrimaryAction={() => setViewingAbout(false)}
            onBackToAuth={() => setViewingAbout(false)}
          />
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-stretch max-w-6xl mx-auto">
            {/* Left 7 Columns: Platform Value Proposition & Agent Highlights */}
            <section className="lg:col-span-7 flex flex-col justify-between bg-white border border-[#DADCE0] rounded-xl p-8 lg:p-10 space-y-8">
              <div className="space-y-4">
                <div className="inline-flex items-center gap-2 text-xs font-medium text-[#1A73E8]">
                  <span>Google Gemini Multi-Agent Pipeline</span>
                  <span aria-hidden="true">·</span>
                  <span className="text-[#137333]">Clinical &amp; Custom CSV Ready</span>
                </div>

                <div className="flex items-center gap-3.5">
                  <ClinSynthLogo size={44} />
                  <h1
                    className="text-2xl lg:text-4xl font-bold tracking-tight text-[#202124] leading-tight"
                    style={{ textWrap: 'balance' }}
                  >
                    ClinSynth
                  </h1>
                </div>

                <p className="text-sm lg:text-base text-[#5F6368] leading-relaxed max-w-2xl">
                  Expand clinical adverse-event tables or any custom uploaded CSV dataset into
                  high-diversity, schema-validated synthetic records. Four coordinated Google Gemini
                  agents profile your dataset, synthesize grounded variants, audit quality, and
                  present bulleted Supervisor verdicts for human sign-off.
                </p>
              </div>

              {/* 4 Agent Highlights with Google Brand Colors */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 pt-4 border-t border-[#DADCE0]">
                <div className="flex items-start gap-3">
                  <div className="w-9 h-9 rounded-lg bg-[#E8F0FE] text-[#1A73E8] flex items-center justify-center shrink-0">
                    <Network className="w-4 h-4" />
                  </div>
                  <div>
                    <div className="text-xs font-bold text-[#202124]">Supervisor Agent</div>
                    <p className="text-xs text-[#5F6368] mt-0.5 leading-relaxed">
                      Delegates tasks, tracks Gemini call budgets, and issues bulleted verdicts.
                    </p>
                  </div>
                </div>

                <div className="flex items-start gap-3">
                  <div className="w-9 h-9 rounded-lg bg-[#FEF7E0] text-[#B06000] flex items-center justify-center shrink-0">
                    <ScanSearch className="w-4 h-4" />
                  </div>
                  <div>
                    <div className="text-xs font-bold text-[#202124]">Seed Profiler Agent</div>
                    <p className="text-xs text-[#5F6368] mt-0.5 leading-relaxed">
                      Quantifies any uploaded CSV and designs domain-matched synthetic fields.
                    </p>
                  </div>
                </div>

                <div className="flex items-start gap-3">
                  <div className="w-9 h-9 rounded-lg bg-[#E8F0FE] text-[#1A73E8] flex items-center justify-center shrink-0">
                    <Layers className="w-4 h-4" />
                  </div>
                  <div>
                    <div className="text-xs font-bold text-[#202124]">Record Generator Agent</div>
                    <p className="text-xs text-[#5F6368] mt-0.5 leading-relaxed">
                      Synthesizes multi-variant records grounded in seed rows without copy-pasting.
                    </p>
                  </div>
                </div>

                <div className="flex items-start gap-3">
                  <div className="w-9 h-9 rounded-lg bg-[#E6F4EA] text-[#137333] flex items-center justify-center shrink-0">
                    <ShieldCheck className="w-4 h-4" />
                  </div>
                  <div>
                    <div className="text-xs font-bold text-[#202124]">QA &amp; Grounding Reviewer</div>
                    <p className="text-xs text-[#5F6368] mt-0.5 leading-relaxed">
                      Validates rules, scores 1–5 grounding, and refines flagged rows automatically.
                    </p>
                  </div>
                </div>
              </div>

              <div className="pt-4 border-t border-[#DADCE0] flex flex-wrap items-center justify-between gap-4">
                <span className="text-xs text-[#5F6368]">
                  New to the platform? Read the concise architecture &amp; parameter guide first.
                </span>
                <button
                  type="button"
                  onClick={() => setViewingAbout(true)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-[#1A73E8] bg-[#E8F0FE] rounded-lg hover:bg-[#D2E3FC] transition-colors whitespace-nowrap shrink-0"
                >
                  <BookOpen className="w-3.5 h-3.5" />
                  Read About Platform
                </button>
              </div>
            </section>

            {/* Right 5 Columns: Instant Frictionless Login / Sign Up Form (No Auth Verification) */}
            <section className="lg:col-span-5 bg-white border border-[#DADCE0] rounded-xl overflow-hidden flex flex-col justify-between">
              <div className="grid grid-cols-4 h-1">
                <div className="bg-[#4285F4]" />
                <div className="bg-[#EA4335]" />
                <div className="bg-[#FBBC04]" />
                <div className="bg-[#34A853]" />
              </div>

              <div className="p-8 space-y-6 flex-1">
                {/* Segmented Login / Sign Up Switch */}
                <div className="grid grid-cols-2 gap-1 p-1 bg-[#F1F3F4] rounded-lg">
                  <button
                    type="button"
                    onClick={() => setAuthMode('login')}
                    className={`inline-flex items-center justify-center gap-1.5 py-2 text-xs font-semibold rounded-md transition-colors whitespace-nowrap ${
                      authMode === 'login'
                        ? 'bg-white text-[#1A73E8] shadow-xs'
                        : 'text-[#5F6368] hover:text-[#202124]'
                    }`}
                  >
                    <LogIn className="w-3.5 h-3.5" />
                    Log In
                  </button>
                  <button
                    type="button"
                    onClick={() => setAuthMode('signup')}
                    className={`inline-flex items-center justify-center gap-1.5 py-2 text-xs font-semibold rounded-md transition-colors whitespace-nowrap ${
                      authMode === 'signup'
                        ? 'bg-white text-[#1A73E8] shadow-xs'
                        : 'text-[#5F6368] hover:text-[#202124]'
                    }`}
                  >
                    <UserPlus className="w-3.5 h-3.5" />
                    Sign Up
                  </button>
                </div>

                <div>
                  <h2 className="text-lg font-bold text-[#202124]">
                    {authMode === 'login'
                      ? 'Welcome Back to Your Workspace'
                      : 'Create Your Workspace Profile'}
                  </h2>
                  <p className="text-xs text-[#5F6368] mt-1 leading-relaxed">
                    {authMode === 'login'
                      ? 'Instant workspace entry—no password verification or external authentication required.'
                      : 'Set up your reviewer display profile to launch and approve synthetic data batches immediately.'}
                  </p>
                </div>

                <form onSubmit={handleSubmit} className="space-y-4">
                  {authMode === 'signup' && (
                    <div className="space-y-1.5">
                      <label className="block text-xs font-semibold text-[#202124]">
                        Full Name
                      </label>
                      <div className="relative">
                        <User className="w-4 h-4 text-[#5F6368] absolute left-3 top-1/2 -translate-y-1/2" />
                        <input
                          type="text"
                          value={name}
                          onChange={(e) => setName(e.target.value)}
                          placeholder="Dr. Maya Lin"
                          className="w-full pl-9 pr-3 py-2 text-xs bg-white border border-[#DADCE0] rounded-lg text-[#202124] placeholder:text-[#9AA0A6] focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                        />
                      </div>
                    </div>
                  )}

                  <div className="space-y-1.5">
                    <label className="block text-xs font-semibold text-[#202124]">
                      Work or Research Email
                    </label>
                    <div className="relative">
                      <Mail className="w-4 h-4 text-[#5F6368] absolute left-3 top-1/2 -translate-y-1/2" />
                      <input
                        type="text"
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        placeholder="researcher@clinical-ai.org"
                        className="w-full pl-9 pr-3 py-2 text-xs bg-white border border-[#DADCE0] rounded-lg text-[#202124] placeholder:text-[#9AA0A6] focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                      />
                    </div>
                  </div>

                  {authMode === 'login' ? (
                    <div className="space-y-1.5">
                      <label className="block text-xs font-semibold text-[#202124]">
                        Display Name <span className="font-normal text-[#5F6368]">(Optional)</span>
                      </label>
                      <div className="relative">
                        <User className="w-4 h-4 text-[#5F6368] absolute left-3 top-1/2 -translate-y-1/2" />
                        <input
                          type="text"
                          value={name}
                          onChange={(e) => setName(e.target.value)}
                          placeholder="Clinical Reviewer"
                          className="w-full pl-9 pr-3 py-2 text-xs bg-white border border-[#DADCE0] rounded-lg text-[#202124] placeholder:text-[#9AA0A6] focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                        />
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      <label className="block text-xs font-semibold text-[#202124]">
                        Team or Specialty
                      </label>
                      <div className="relative">
                        <Building2 className="w-4 h-4 text-[#5F6368] absolute left-3 top-1/2 -translate-y-1/2" />
                        <input
                          type="text"
                          value={organization}
                          onChange={(e) => setOrganization(e.target.value)}
                          placeholder="Clinical Data Science"
                          className="w-full pl-9 pr-3 py-2 text-xs bg-white border border-[#DADCE0] rounded-lg text-[#202124] placeholder:text-[#9AA0A6] focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                        />
                      </div>
                    </div>
                  )}

                  <button
                    type="submit"
                    className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-[#1A73E8] rounded-lg hover:bg-[#1557B0] transition-colors whitespace-nowrap"
                  >
                    {authMode === 'login' ? (
                      <>
                        <LogIn className="w-3.5 h-3.5" />
                        Log In to Platform
                      </>
                    ) : (
                      <>
                        <UserPlus className="w-3.5 h-3.5" />
                        Sign Up &amp; Launch Platform
                      </>
                    )}
                  </button>
                </form>
              </div>

              <div className="px-8 py-4 bg-[#F8F9FA] border-t border-[#DADCE0] flex items-center justify-between text-xs text-[#5F6368]">
                <span>
                  {authMode === 'login' ? 'First time here?' : 'Already have a profile?'}
                </span>
                <button
                  type="button"
                  onClick={() => setAuthMode(authMode === 'login' ? 'signup' : 'login')}
                  className="font-semibold text-[#1A73E8] hover:text-[#1557B0]"
                >
                  {authMode === 'login' ? 'Switch to Sign Up' : 'Switch to Log In'}
                </button>
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  );
};
