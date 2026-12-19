# Loppuprojekti: kävelyn analyysi kiihtyvyys- ja GPS-datasta

import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium
from scipy.signal import butter, filtfilt

# ------------------------------------------------------------------
BASE_URL = "https://raw.githubusercontent.com/Elmo-oamk/Matematiikka-fysiikka-loppuprojekti-elmo/refs/heads/main/"
ACC_FILE = BASE_URL + "Accelerometer.csv"
LOC_FILE = BASE_URL + "Location.csv"

KOMPONENTTI = "y"     # x, y tai z: valitse se, jossa kävely näkyy selvimmin
ALKU_POIS = 0.0       # sekunteja alusta pois (esim. odotus GPS-signaalia)
LOPPU_POIS = 0.0      # sekunteja lopusta pois
RAJATAAJUUS = 4.0     # alipäästösuodattimen rajataajuus (Hz), askeleet n. 1.5–3 Hz
GPS_TARKKUUS = 20.0   # hylätään GPS-pisteet, joiden epätarkkuus on yli tämän (m)


# ------------------------------------------------------------------
# APUFUNKTIOT
# ------------------------------------------------------------------
def lue_kiihtyvyys(polku):
    """Phyphoxin Accelerometer.csv: sarakkeet aika, x, y, z."""
    df = pd.read_csv(polku)
    df = df.iloc[:, :4]
    df.columns = ["t", "x", "y", "z"]
    return df


def lue_sijainti(polku):
    """Phyphoxin Location.csv: poimitaan aika, leveys- ja pituuspiiri.
    Epätarkat pisteet hylätään, koska GPS:n heittely kasvattaa laskettua matkaa."""
    df = pd.read_csv(polku)
    tarkkuus = [c for c in df.columns if "Horizontal Accuracy" in c]
    if tarkkuus:
        df = df[df[tarkkuus[0]] <= GPS_TARKKUUS]
    aika = df.columns[0]
    lat = [c for c in df.columns if "Lat" in c][0]
    lon = [c for c in df.columns if "Long" in c][0]
    df = df[[aika, lat, lon]].dropna()
    df.columns = ["t", "lat", "lon"]
    return df


def rajaa(df, alku, loppu):
    """Poistaa datasta alku- ja loppupätkän ja nollaa ajan."""
    t_max = df["t"].max()
    if len(df) == 0 or alku + loppu >= t_max:
        st.error(f"Datassa on {len(df)} riviä ja kesto {t_max} s. Tiedosto on tyhjä, "
                 f"tai ALKU_POIS + LOPPU_POIS ({alku + loppu} s) on pidempi kuin mittaus.")
        st.stop()
    df = df[(df["t"] >= alku) & (df["t"] <= t_max - loppu)].copy()
    df["t"] = df["t"] - df["t"].iloc[0]
    return df.reset_index(drop=True)


def alipaasto(data, rajataajuus, fs, kertaluku=3):
    """Butterworth-alipäästösuodatus. filtfilt suodattaa eteen- ja taaksepäin,
    jolloin signaali ei siirry ajassa."""
    nyq = fs / 2
    b, a = butter(kertaluku, rajataajuus / nyq, btype="low")
    return filtfilt(b, a, data)


def askeleet_suodatetusta(signaali):
    """Yksi askel = yksi kokonainen jakso, eli kaksi nollan ylitystä."""
    s = signaali - np.mean(signaali)
    ylitykset = np.sum(np.diff(np.sign(s)) != 0)
    return ylitykset / 2


def tehospektri(signaali, dt):
    """Palauttaa taajuudet ja tehospektritiheyden (vain positiiviset taajuudet)."""
    N = len(signaali)
    s = signaali - np.mean(signaali)       # poistetaan vakiotaso (0 Hz piikki)
    fourier = np.fft.fft(s, N)
    psd = (fourier * np.conj(fourier)).real / N
    freq = np.fft.fftfreq(N, dt)
    L = np.arange(1, N // 2)               # 0 < f < Nyquist
    return freq[L], psd[L]


def haversine(lat1, lon1, lat2, lon2):
    """Kahden GPS-pisteen välinen etäisyys metreinä."""
    R = 6371000
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------
# DATA JA LASKENTA
# ------------------------------------------------------------------
acc = rajaa(lue_kiihtyvyys(ACC_FILE), ALKU_POIS, LOPPU_POIS)
loc = rajaa(lue_sijainti(LOC_FILE), ALKU_POIS, LOPPU_POIS)

# Näytteenottotaajuus kiihtyvyysdatasta
dt = np.mean(np.diff(acc["t"]))
fs = 1 / dt

# 1) Askelmäärä suodatetusta datasta
acc["suodatettu"] = alipaasto(acc[KOMPONENTTI].values, RAJATAAJUUS, fs)
askeleet_suod = askeleet_suodatetusta(acc["suodatettu"].values)

# 2) Askelmäärä Fourier-analyysin perusteella
freq, psd = tehospektri(acc[KOMPONENTTI].values, dt)
alue = (freq > 0.5) & (freq < 4)           # kävelyn ja juoksun askeltaajuudet
f_askel = freq[alue][np.argmax(psd[alue])]
kesto = acc["t"].iloc[-1]
askeleet_fourier = f_askel * kesto

# 3) Matka ja keskinopeus GPS-datasta
loc["dist"] = np.append(
    0, haversine(loc["lat"].values[:-1], loc["lon"].values[:-1],
                 loc["lat"].values[1:], loc["lon"].values[1:]))
matka = loc["dist"].sum()                  # m
gps_kesto = loc["t"].iloc[-1]              # s
keskinopeus = matka / gps_kesto            # m/s

# 4) Askelpituus
askelpituus = matka / askeleet_suod        # m


# ------------------------------------------------------------------
# VISUALISOINTI
# ------------------------------------------------------------------
st.title("Kävelyn analyysi")
st.write(
    f"Mittauksen kesto {kesto / 60:.1f} min. Analyysissä käytetään kiihtyvyyden "
    f"**{KOMPONENTTI}-komponenttia**, jossa askelrytmi erottuu selvimmin."
)

st.header("Tulokset")
c1, c2 = st.columns(2)
c1.metric("Askelmäärä (suodatettu data)", f"{askeleet_suod:.0f}")
c2.metric("Askelmäärä (Fourier)", f"{askeleet_fourier:.0f}")
c1.metric("Keskinopeus", f"{keskinopeus:.2f} m/s", f"{keskinopeus * 3.6:.1f} km/h",
          delta_color="off")
c2.metric("Kuljettu matka", f"{matka / 1000:.2f} km")
c1.metric("Askelpituus", f"{askelpituus * 100:.0f} cm")
c2.metric("Askeltaajuus (Fourier)", f"{f_askel:.2f} Hz")

st.header("Suodatettu kiihtyvyysdata")
st.write(
    f"{KOMPONENTTI}-komponentti alipäästösuodatettuna (rajataajuus {RAJATAAJUUS} Hz). "
    "Suodattimena on 3. kertaluvun Butterworth-alipäästösuodatin. "
    "Se poistaa nopean kohinan, jolloin jokainen askel näkyy yhtenä aaltona. "
    "Askeleet lasketaan nollakohtien ylityksistä: kaksi ylitystä = yksi askel."
)
alku, loppu = st.slider("Näytettävä aikaväli (s)", 0.0, float(kesto),
                        (0.0, min(30.0, float(kesto))), step=1.0)
valittu = acc[(acc["t"] >= alku) & (acc["t"] <= loppu)]
st.line_chart(valittu, x="t", y="suodatettu", x_label="Aika (s)",
              y_label="Kiihtyvyys (m/s²)")

st.write("Koko mittaus:")
st.line_chart(acc, x="t", y="suodatettu", x_label="Aika (s)",
              y_label="Kiihtyvyys (m/s²)")

# Lähikuva komponentin valintaa varten
keski = kesto / 2
lahikuva = acc[(acc["t"] > keski) & (acc["t"] < keski + 10)]

st.header("Tehospektritiheys")
st.write(
    f"Spektrin korkein piikki kertoo hallitsevan taajuuden, eli askeltaajuuden "
    f"{f_askel:.2f} Hz. Askelmäärä = askeltaajuus × kesto."
)
spektri = pd.DataFrame({"Taajuus (Hz)": freq, "Teho": psd})
spektri = spektri[spektri["Taajuus (Hz)"] < 10]
st.line_chart(spektri, x="Taajuus (Hz)", y="Teho", x_label="Taajuus (Hz)",
              y_label="Teho")

st.header("Reitti kartalla")
kartta = folium.Map(location=[loc["lat"].mean(), loc["lon"].mean()], zoom_start=15)
folium.PolyLine(loc[["lat", "lon"]].values, color="blue", weight=4).add_to(kartta)
folium.Marker(loc[["lat", "lon"]].values[0], tooltip="Alku",
              icon=folium.Icon(color="green")).add_to(kartta)
folium.Marker(loc[["lat", "lon"]].values[-1], tooltip="Loppu",
              icon=folium.Icon(color="red")).add_to(kartta)
st_folium(kartta, width=900, height=500)

with st.expander("Komponentin valinta: kaikki raakakomponentit"):
    st.write("Komponentti, jossa jaksollinen askelrytmi erottuu selvimmin, valittiin analyysiin.")
    st.line_chart(lahikuva, x="t", y=["x", "y", "z"], x_label="Aika (s)",
                  y_label="Kiihtyvyys (m/s²)")
