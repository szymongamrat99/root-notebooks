import ROOT
######################## DOUBLE GAUSSIAN WITH A SINGLE MEAN FOR FITTING ########################

ROOT.gInterpreter.Declare("""
#include <cmath>
#include <vector>
#include <Math/Vector4D.h>
#include <ROOT/RVec.hxx>

// ==========================================
// 1. Funkcje fitowania (Double Gaussian)
// ==========================================
double double_gaussian_cpp(double *x, double *par) {
    double xx = x[0];
    double amp = par[0];
    double mean = par[1];
    double sigma1 = par[2];
    double sigma2 = par[3];
    double fraction = par[4];
    
    if (sigma1 <= 0 || sigma2 <= 0) return 1e9;
    
    double gauss1 = std::exp(-0.5 * std::pow((xx - mean) / sigma1, 2)) / (sigma1 * std::sqrt(2 * M_PI));
    double gauss2 = std::exp(-0.5 * std::pow((xx - mean) / sigma2, 2)) / (sigma2 * std::sqrt(2 * M_PI));
    
    return amp * (fraction * gauss1 + (1 - fraction) * gauss2);
}

double single_gauss_comp1(double *x, double *par) {
    double xx = x[0];
    double amp = par[0];
    double mean = par[1];
    double sigma = par[2];
    double fraction = par[3];
    if (sigma <= 0) return 0;
    double g = std::exp(-0.5 * std::pow((xx - mean) / sigma, 2)) / (sigma * std::sqrt(2 * M_PI));
    return amp * fraction * g;
}

double single_gauss_comp2(double *x, double *par) {
    double xx = x[0];
    double amp = par[0];
    double mean = par[1];
    double sigma = par[2];
    double fraction = par[3];
    if (sigma <= 0) return 0;
    double g = std::exp(-0.5 * std::pow((xx - mean) / sigma, 2)) / (sigma * std::sqrt(2 * M_PI));
    return amp * (1.0 - fraction) * g;
}

// Funkcja Crystal Ball (5 parametrów: N, mean, sigma, alpha, n)
// par[0]: Normalizacja (Amplitude / Area)
// par[1]: Średnia (Mean)
// par[2]: Sigma (Resolution)
// par[3]: Alpha (Punkt przejścia Gaussa w ogon potęgowy)
// par[4]: n (Wykładnik potęgi ogona)
double crystal_ball_cpp(double *x, double *par) {
    double xx = x[0];
    double norm  = par[0];
    double mean  = par[1];
    double sigma = par[2];
    double alpha = par[3];
    double n     = par[4];

    if (sigma <= 0) return 1e9;

    double z = (xx - mean) / sigma;
    if (alpha < 0) z = -z;

    double abs_alpha = std::abs(alpha);

    if (z >= -abs_alpha) {
        return norm * std::exp(-0.5 * z * z);
    } else {
        double a = std::pow(n / abs_alpha, n) * std::exp(-0.5 * abs_alpha * abs_alpha);
        double b = n / abs_alpha - abs_alpha;
        return norm * a * std::pow(b - z, -n);
    }
}

// ==========================================
// 2. Obliczanie masy naładowanych kaonów
// ==========================================
double calc_m_K_charged(double px1, double py1, double pz1, double m1,
                        double px2, double py2, double pz2, double m2) {
    double E1 = std::sqrt(px1*px1 + py1*py1 + pz1*pz1 + m1*m1);
    double E2 = std::sqrt(px2*px2 + py2*py2 + pz2*pz2 + m2*m2);
    
    ROOT::Math::PxPyPzEVector p4_1(px1, py1, pz1, E1);
    ROOT::Math::PxPyPzEVector p4_2(px2, py2, pz2, E2);
    
    return (p4_1 + p4_2).M();
}

// ==========================================
// 3. Funkcje pomocnicze (promienie i współrzędne)
// ==========================================
double calc_spherical_radius(const ROOT::RVec<double>& k, const ROOT::RVec<double>& ip) {
    if (k.size() > 8 && ip.size() > 2) {
        return sqrt(pow(k[6] - ip[0], 2) + pow(k[7] - ip[1], 2) + pow(k[8] - ip[2], 2));
    }
    return -999.0;
}
    
double calc_cylindrical_radius(const ROOT::RVec<double>& k, const ROOT::RVec<double>& ip) {
    if (k.size() > 7 && ip.size() > 1) {
        return hypot(k[6] - ip[0], k[7] - ip[1]);
    }
    return -999.0;
}
    
double calc_z_component(const ROOT::RVec<double>& k, const ROOT::RVec<double>& ip) {
    if (k.size() > 8 && ip.size() > 2) {
        return k[8] - ip[2];
    }
    return -999.0;
}

double magnitude(const ROOT::RVec<double>& v) {
    if (v.size() > 2) {
        return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    }
    return -999.0;
}

// ==========================================
// 4. Ellipse cut on minv plane
// =========================================
bool ellipse_cut_func(double u, double v)
{
  double u0 = -92.9524, v0 = 7.1644, su = 33.7633, sv = 42.0163, rho = 0.556;
  double n_sigma_cut = 2.5;

  double du = u - u0;
  double dv = v - v0;
  double inv_rho2 = 1.0 / (1.0 - rho * rho);

  double dist2 = inv_rho2 * ((du * du) / (su * su) +
                              (dv * dv) / (sv * sv) -
                              2.0 * rho * (du * dv) / (su * sv));

  return std::sqrt(std::max(0.0, dist2)) > n_sigma_cut;
}

// ==========================================
// 4. Cosine between two vectors
// ==========================================
double cosine_between_vectors(const ROOT::RVec<double>& v1, const ROOT::RVec<double>& v2) {
    if (v1.size() > 2 && v2.size() > 2) {
        double dot_product = v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2];
        double mag_v1 = std::sqrt(v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]);
        double mag_v2 = std::sqrt(v2[0]*v2[0] + v2[1]*v2[1] + v2[2]*v2[2]);
        if (mag_v1 > 0 && mag_v2 > 0) {
            return dot_product / (mag_v1 * mag_v2);
        }
    }
    return -999.0;
}

// ==========================================
// 5. Cut on m1 vs m2 plane
// ==========================================
bool m1_vs_m2_cut(const double& m1, const double& m2, const double& cut1, const double& cut2) {
    double u = (m1 + m2) / std::sqrt(2.0);
    double v = (m1 - m2) / std::sqrt(2.0);

    return std::abs(u) < cut1 && std::abs(v) < cut2;
}

// ==========================================
// 6. Pair the track momenta
// ==========================================
#include <vector>
#include <cmath>

std::vector<ROOT::RVec<double>> get_matched_vector(const ROOT::RVec<double>& trk1, const ROOT::RVec<double>& trk2, const ROOT::RVec<double>& trk1MC, const ROOT::RVec<double>& trk2MC) 
{    
    if (trk1.size() >= 2 && trk1MC.size() >= 2) {
        
        // Lambda licząca kwadrat odległości 3D
        auto dist3d_sq = [](const ROOT::RVec<double>& v1, const ROOT::RVec<double>& v2) {
            double dx = v1[0] - v2[0];
            double dy = v1[1] - v2[1];
            double dz = v1[2] - v2[2];
            return dx * dx + dy * dy + dz * dz;
        };

        // Koszt dla wariantu prostego (reco0->mc0, reco1->mc1)
        double cost_straight = dist3d_sq(trk1, trk1MC) + 
                               dist3d_sq(trk2, trk2MC);
                               
        // Koszt dla wariantu skrzyżowanego (reco0->mc1, reco1->mc0)
        double cost_swapped  = dist3d_sq(trk1, trk2MC) + 
                               dist3d_sq(trk2, trk1MC);

        // Jeśli wariant skrzyżowany jest lepszy, zamieniamy elementy miejscami
        if (cost_swapped < cost_straight) {
          return {trk2, trk1};
        }
    }
    
    return {trk1, trk2};
}

// ==========================================
// 7. Lorentz transformation
// ==========================================
#include <TLorentzVector.h>

ROOT::RVec<double> lorentz_transform(const ROOT::RVec<double>& p, const double& E_mother, const double& px_mother, const double& py_mother, const double& pz_mother) {
    TLorentzVector p_vec(p[0], p[1], p[2], p[3]);
    TLorentzVector mother_vec(px_mother, py_mother, pz_mother, E_mother);
    TLorentzVector p_boosted = p_vec;
    p_boosted.Boost(-mother_vec.BoostVector());
    return {p_boosted.Px(), p_boosted.Py(), p_boosted.Pz(), p_boosted.E()};
}

// ==========================================
// 8. Find semileptonic ks kl decays
// ==========================================
int find_ks_kl_semileptonic(const int mctruth,
                            const int ntmc, 
                            const int nvtxmc,
                            const ROOT::RVec<int>& vtxmc,
                            const ROOT::RVec<int>& mother, 
                            const ROOT::RVec<int>& pidmc)
{
  if (mctruth != 5 && mctruth != 0 && mctruth != -1)
    return -1;

  int muonpluskl = 0;
  int muonminuskl = 0;
  int positronkl = 0;
  int electronkl = 0;
  int pipluskl = 0;
  int piminuskl = 0;

  int muonplusks = 0;
  int muonminusks = 0;
  int positronks = 0;
  int electronks = 0;
  int piplusks = 0;
  int piminusks = 0;

  for (int j = 0; j < ntmc; ++j)
  {
    if (mother[vtxmc[j] - 1] == 10)
    {
      switch (pidmc[j])
      {
        case 5:
          muonpluskl++;
          break;
        case 6:
          muonminuskl++;
          break;
        case 2:
          positronkl++;
          break;
        case 3:
          electronkl++;
          break;
        case 8:
          pipluskl++;
          break;
        case 9:
          piminuskl++;
          break;
      }
    }

    if (mother[vtxmc[j] - 1] == 16)
    {
      switch (pidmc[j])
      {
        case 5:
          muonplusks++;
          break;
        case 6:
          muonminusks++;
          break;
        case 2:
          positronks++;
          break;
        case 3:
          electronks++;
          break;
        case 8:
          piplusks++;
          break;
        case 9:
          piminusks++;
          break;
      }
    }
  }

  bool condKL = (muonpluskl + muonminuskl + positronkl + electronkl) == 1 && (pipluskl + piminuskl) == 1;
  bool condKS = (muonplusks + muonminusks + positronks + electronks) == 1 && (piplusks + piminusks) == 1;

  if (condKL && !condKS)
    return 10;
  if (!condKL && condKS)
    return 16;
  if (condKL && condKS)
    return 26;
  return -1;
}

// ==========================================
// 9. Find neutral clusters
// ==========================================
int neutral_clusters_num(const int nclu, const int ntcl, const ROOT::RVec<int>& asscl)
{
  Int_t neucluind = 0;
  for (Int_t i = 1; i <= nclu; ++i)
  { // Fortran: 1-based
    Bool_t neuclu = true;
    for (Int_t j = 1; j <= ntcl; ++j)
    {
      if (asscl[j - 1] == i)
      { // C++: 0-based
        neuclu = false;
        break;
      }
    }
    if (neuclu)
    {
      ++neucluind;
    }
  }

  return neucluind;
}

// Calculate photon emission angle
double photon_emission_angle(const double px, const double py, const double pz)
{
  if (px == 0 && py == 0 && pz == 0)
    return 0;

  return atan2(sqrt(px*px + py*py), pz) * 180.0 / M_PI;
}

// Calculate photons separation angle
double photons_separation_angle(const double px1, const double py1, const double pz1,
                                const double px2, const double py2, const double pz2)
{
  double dot_product = px1 * px2 + py1 * py2 + pz1 * pz2;
  double mag1 = sqrt(px1 * px1 + py1 * py1 + pz1 * pz1);
  double mag2 = sqrt(px2 * px2 + py2 * py2 + pz2 * pz2);
  if (mag1 == 0 || mag2 == 0)
    return 0;
  double cos_angle = dot_product / (mag1 * mag2);
  if (cos_angle > 1.0) cos_angle = 1.0;
  if (cos_angle < -1.0) cos_angle = -1.0;
  return acos(cos_angle) * 180.0 / M_PI;
}

// Calculate charged momentum independently from tracks
ROOT::RVec<double> charged_momentum_with_missing_mass(
    const double Bpx, const double Bpy, const double Bpz,
    const double Broots,
    const double Bx, const double By, const double Bz,
    const double xch, const double ych, const double zch,
    const double mK, const double /*mPhi*/)
{
  const double dx = xch - Bx;
  const double dy = ych - By;
  const double dz = zch - Bz;
  const double d = std::hypot(dx, dy, dz);
  if (d == 0.0) {
    return {0.0,
            0.0,
            0.0,
            0.0};
  }

  const double pphi2 = Bpx * Bpx + Bpy * Bpy + Bpz * Bpz;
  const double pphi = std::sqrt(pphi2);
  const double M2 = Broots * Broots;
  const double Ephi = std::sqrt(M2 + pphi2);

  TVector3 p_versor_ch(dx / d, dy / d, dz / d);
  double cos_alpha = 0.0;
  if (pphi > 0.0) {
    TVector3 p_versor_phi(Bpx / pphi, Bpy / pphi, Bpz / pphi);
    cos_alpha = std::clamp(p_versor_ch.Dot(p_versor_phi), -1.0, 1.0);
  }

  const double sin2_alpha = std::max(0.0, 1.0 - cos_alpha * cos_alpha);
  const double disc = M2 * M2 - 4.0 * mK * mK * (M2 + pphi2 * sin2_alpha);
  const double denominator = 2.0 * (Ephi * Ephi - pphi2 * cos_alpha * cos_alpha);

  if (disc < 0.0 || std::abs(denominator) < 1e-12) {
    return {0.0,
            0.0,
            0.0,
            0.0};
  }

  const double numerator = M2 * pphi * cos_alpha + Ephi * std::sqrt(disc);
  const double pK = numerator / denominator;
  if (pK < 0.0) {
    return {0.0,
            0.0,
            0.0,
            0.0};
  }

  p_versor_ch.SetMag(pK);
  const double EK = std::hypot(pK, mK);

  return {p_versor_ch.X(), p_versor_ch.Y(), p_versor_ch.Z(), EK};
}
""")


def add_charged_kaon_mass(
    df,
    out_col: str,
    m_plus: float,  # Masa dla cząstki DODATNIEJ (+)
    m_minus: float,  # Masa dla cząstki UJEMNEJ (-)
    t1_cols="trk1[0], trk1[1], trk1[2]",
    t2_cols="trk2[0], trk2[1], trk2[2]",
    q1_col="Curv1",  # Kolumna określająca znak ładunku pierwszego śladu
):
    """Oblicza masę niezmienniczą dwóch śladów, przypisując masę m_plus

    do cząstki dodatniej (+) oraz m_minus do ujemnej (-).
    """
    # 1. Obliczamy masę pod hipotezą: trk1 (+), trk2 (-)
    df_temp = df.Define(
        f"_{out_col}_pos1",
        f"calc_m_K_charged({t1_cols}, {m_plus}, {t2_cols}, {m_minus})",
    )

    # 2. Obliczamy masę pod hipotezą: trk1 (-), trk2 (+)
    df_temp = df_temp.Define(
        f"_{out_col}_pos2",
        f"calc_m_K_charged({t1_cols}, {m_minus}, {t2_cols}, {m_plus})",
    )

    # 3. Wybieramy właściwą masę na podstawie znaku ładunku pierwszego śladu
    return df_temp.Define(
        out_col, f"{q1_col} < 0 ? _{out_col}_pos1 : _{out_col}_pos2"
    )