import { Injectable, signal } from '@angular/core';

import { ProfileConfig } from '../shared/types';

const STORAGE_KEY = 'he-rec.activeUser';

@Injectable({ providedIn: 'root' })
export class UserService {
  readonly activeProfile = signal<ProfileConfig | null>(null);

  constructor() {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY);
      if (raw) this.activeProfile.set(JSON.parse(raw));
    } catch {
    }
  }

  login(profile: ProfileConfig): void {
    this.activeProfile.set(profile);
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(profile));
    } catch {}
  }

  logout(): void {
    this.activeProfile.set(null);
    try {
      sessionStorage.removeItem(STORAGE_KEY);
    } catch {}
  }
}
