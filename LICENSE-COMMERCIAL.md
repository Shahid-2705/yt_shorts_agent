> **STARTER TEMPLATE NOTICE:** This Commercial License Agreement is a starter template pending final legal review prior to commercial marketplace publication. Replace any bracketed placeholders before live distribution.

# Commercial License Agreement (`yt_shorts_agent`)

**Copyright (c) 2026 Mohamed Shahid H. All Rights Reserved.**  
**Marketplace / Licensing Portal:** `[Commercial License / Marketplace Listing]`  
**Support Contact:** `[Support Email / Contact URL]`

This Commercial License Agreement ("Agreement") governs your purchase and commercial use of the `yt_shorts_agent` software package, including source code, configuration schemas, scripts, character/comedy prompt templates, and accompanying documentation ("Software"), licensed by **Mohamed Shahid H** ("Licensor") to the purchasing individual or single business entity ("Licensee" or "You").

By downloading, installing, copying, or using the Software under a paid commercial order, You agree to be bound by the terms of this Agreement.

---

## 1. Grant of Commercial License (Single-Creator / Single-Channel Scope)

Subject to full payment of the applicable license fee and continuous compliance with this Agreement, Licensor grants Licensee a **non-exclusive, non-transferable, non-sublicensable, revocable** license to:

1. Install and execute the Software on local or private workstation/server hardware owned or controlled by Licensee.
2. Modify the Software and configuration files solely for Licensee's internal workflow customization.
3. Generate, render, package, schedule, and publish monetized or commercial YouTube Shorts and related video outputs for **one (1) YouTube channel** (or one single-creator brand workspace covered by this seat).

**Multi-Channel / Agency Use:** Operating the Software across multiple distinct commercial YouTube channels, managing client accounts as a service/agency, or deploying seats across multiple team members requires purchasing a separate license seat per channel or executing a dedicated multi-channel/agency license with Licensor.

---

## 2. Strict Prohibition on Redistribution, Resale & Sublicensing

Except as expressly permitted in Section 1, Licensee **SHALL NOT**, directly or indirectly:

1. **Redistribute, resell, rent, lease, lend, sublicense, publish, or share** the Software, source code, prompt bibles, or packaged commercial archive (in whole or in part) with any third party, whether free of charge or for compensation.
2. Upload the commercial bundle or modified copies of the Software to any public repository, file-sharing site, marketplace, or peer-to-peer network.
3. Offer the Software as a hosted software-as-a-service (SaaS), API, white-label product, or multi-tenant automation service to third parties.
4. Remove or alter any copyright, trademark, or third-party attribution notices (`LICENSE.md`, `THIRD_PARTY_NOTICES.md`).

---

## 3. Licensee Responsibilities (YouTube OAuth Credentials & Platform Compliance)

Licensee acknowledges and agrees that:

1. **Own Google Cloud & YouTube OAuth Credentials:** The Software does **not** include Google Cloud API keys, OAuth 2.0 client secrets, or pre-authorized YouTube tokens. Licensee is solely responsible for creating their own Google Cloud project, enabling the YouTube Data API v3 and YouTube Analytics API, supplying their own `client_secrets.json`, and managing their own API quotas and OAuth tokens.
2. **YouTube ToS, YPP & Copyright Compliance:** Although the Software includes automated compliance heuristics (`MonetizationComplianceGate`), automated checks do not constitute legal advice or guarantee channel approval. Licensee is solely responsible for ensuring all generated, clipped, or published content complies with:
   - YouTube Terms of Service and Community Guidelines;
   - YouTube Partner Program (YPP) Monetization Policies (including Reused Content, Inauthentic/Repetitious Content, Made for Kids / COPPA declarations, and Altered or Synthetic Media disclosure rules);
   - Applicable copyright, fair-use/fair-dealing, publicity, and data-protection laws in Licensee's jurisdiction; and
   - Terms of service of any third-party platforms accessed via user-supplied URLs.
3. **Commercial-Safe Models & Third-Party Software:** Third-party libraries, FFmpeg binaries, and AI model weights are **not** bundled inside the Software distribution and are installed separately by Licensee under their respective upstream licenses (detailed in `THIRD_PARTY_NOTICES.md`). Licensee is responsible for keeping `COMMERCIAL_SAFE_MODE=true` and using commercially-permitted model weights (such as `segmind/SSD-1B` under Apache-2.0 or `stabilityai/stable-diffusion-xl-base-1.0` under OpenRAIL++-M) in commercial production. Non-commercial research models (such as `stabilityai/sdxl-turbo`) must never be used for commercial generation.

---

## 4. Intellectual Property Ownership

Licensor retains all right, title, and interest in and to the Software, including all copyrights and proprietary improvements. Licensee retains ownership of Licensee's own original input media, channel credentials, and newly authored outputs created using commercially-cleared dependencies, subject to any applicable upstream AI model license terms.

---

## 5. Disclaimer of Warranties ("As-Is" Software Delivery)

THE SOFTWARE IS PROVIDED **"AS IS"** AND **"AS AVAILABLE"**, WITHOUT WARRANTY OF ANY KIND, EXPRESS, IMPLIED, OR STATUTORY, INCLUDING BUT NOT LIMITED TO WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT, UNINTERRUPTED YOUTUBE API COMPATIBILITY, OR GUARANTEED CHANNEL MONETIZATION, VIEWS, OR REVENUE.

Third-party platforms, APIs (including YouTube Data API v3, `yt-dlp` extractors, and Hugging Face model hubs), and upstream AI models may change or become unavailable outside Licensor's control.

---

## 6. Limitation of Liability

TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW, IN NO EVENT SHALL LICENSOR BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL, EXEMPLARY, OR PUNITIVE DAMAGES (INCLUDING LOSS OF PROFITS, CHANNEL DEMONETIZATION, ACCOUNT SUSPENSION, DATA LOSS, OR BUSINESS INTERRUPTION) ARISING OUT OF OR RELATED TO THIS AGREEMENT OR USE OF THE SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

LICENSOR'S TOTAL AGGREGATE LIABILITY UNDER THIS AGREEMENT SHALL NOT EXCEED THE AMOUNT ACTUALLY PAID BY LICENSEE FOR THE SINGLE COMMERCIAL LICENSE SEAT GIVING RISE TO THE CLAIM.

---

## 7. Term & Termination

This Agreement is effective upon purchase/download and remains in effect until terminated. Your rights under this Agreement terminate automatically without notice if You breach any term of Sections 1 or 2. Upon termination, You must cease all commercial use of the Software and destroy all copies of the Software in Your possession. Sections 2, 3, 4, 5, 6, and 7 survive termination.
