'use client';

import React from 'react';
import { Lightbulb, LightbulbOff } from 'lucide-react';
import { useI18n, Lang } from '@/lib/preferences';

function FlagVN() {
  return (
    <svg viewBox="0 0 30 20" className="w-5 h-3.5 rounded-[2px]" aria-hidden="true">
      <rect width="30" height="20" fill="#da251d" />
      <polygon fill="#ffff00" points="15,4 16.8,9.5 22.5,9.5 17.9,12.9 19.6,18.3 15,15 10.4,18.3 12.1,12.9 7.5,9.5 13.2,9.5" />
    </svg>
  );
}

function FlagEN() {
  return (
    <svg viewBox="0 0 60 40" className="w-5 h-3.5 rounded-[2px]" aria-hidden="true">
      <rect width="60" height="40" fill="#012169" />
      <path d="M0,0 60,40 M60,0 0,40" stroke="#fff" strokeWidth="8" />
      <path d="M0,0 60,40 M60,0 0,40" stroke="#c8102e" strokeWidth="3" />
      <path d="M30,0 V40 M0,20 H60" stroke="#fff" strokeWidth="12" />
      <path d="M30,0 V40 M0,20 H60" stroke="#c8102e" strokeWidth="7" />
    </svg>
  );
}

export default function PreferenceToggles() {
  const { lang, setLang, theme, toggleTheme, t } = useI18n();
  const isDark = theme === 'dark';
  const langs: { id: Lang; label: string; Flag: () => React.ReactElement }[] = [
    { id: 'vi', label: 'VN', Flag: FlagVN },
    { id: 'en', label: 'EN', Flag: FlagEN }
  ];

  return (
    <div className="flex items-center gap-1.5">
      <button
        type="button"
        onClick={toggleTheme}
        title={isDark ? t('Chế độ sáng') : t('Chế độ tối')}
        aria-label={isDark ? t('Chế độ sáng') : t('Chế độ tối')}
        className="p-1.5 rounded-md border border-zinc-800 bg-zinc-900 text-zinc-300 hover:text-zinc-50 hover:border-zinc-600 transition-colors cursor-pointer"
      >
        {isDark ? <LightbulbOff className="w-4 h-4" /> : <Lightbulb className="w-4 h-4 text-amber-500" />}
      </button>

      <div role="group" aria-label={t('Ngôn ngữ')} className="inline-flex rounded-md border border-zinc-800 bg-zinc-900 p-0.5">
        {langs.map(({ id, label, Flag }) => (
          <button
            key={id}
            type="button"
            onClick={() => setLang(id)}
            aria-pressed={lang === id}
            title={label}
            className={`flex items-center gap-1.5 px-1.5 py-1 rounded text-[11px] font-mono font-medium cursor-pointer transition-colors ${
              lang === id ? 'bg-zinc-700 text-zinc-50' : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <Flag />
            {label}
          </button>
        ))}
      </div>
    </div>
  );
}
