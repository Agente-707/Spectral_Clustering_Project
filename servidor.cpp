#include "httplib.h"
#include "json.hpp"
#include <Eigen/Dense>
#include <iostream>
#include <vector>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <fstream>

using namespace std;
using json = nlohmann::json;

string matrixToCSV(const Eigen::MatrixXd& M) {
    ostringstream ss; ss << fixed << setprecision(4);
    for (int i = 0; i < M.rows(); ++i) {
        for (int j = 0; j < M.cols(); ++j) {
            if (j > 0) ss << ","; ss << M(i, j);
        }
        ss << "\n";
    }
    return ss.str();
}

// NUEVO: Comprime la matriz completa a una cuadrícula de 100x100 para la web
vector<double> matrixToHeatmap(const Eigen::MatrixXd& M, int targetSize = 100) {
    int N = M.rows();
    vector<double> res(targetSize * targetSize, 0.0);
    if (N == 0) return res;
    
    for (int i = 0; i < targetSize; ++i) {
        for (int j = 0; j < targetSize; ++j) {
            int r_start = i * N / targetSize;
            int r_end = (i + 1) * N / targetSize;
            int c_start = j * N / targetSize;
            int c_end = (j + 1) * N / targetSize;
            
            double max_val = 0.0;
            for (int r = r_start; r < r_end; ++r) {
                for (int c = c_start; c < c_end; ++c) {
                    if (std::abs(M(r, c)) > std::abs(max_val)) {
                        max_val = M(r, c);
                    }
                }
            }
            res[i * targetSize + j] = max_val;
        }
    }
    return res;
}

int main() {
    httplib::Server svr;
    svr.set_post_routing_handler([](const auto& req, auto& res) { res.set_header("Access-Control-Allow-Origin", "*"); });

    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        std::ifstream t("index.html");
        if (!t.is_open()) { res.status = 404; res.set_content("Falta index.html", "text/plain"); return; }
        std::stringstream buffer; buffer << t.rdbuf();
        res.set_content(buffer.str(), "text/html");
    });

    svr.Post("/procesar", [](const httplib::Request& req, httplib::Response& res) {
        try {
            auto datos = json::parse(req.body);
            vector<int> img = datos["pixeles"]; 
            int FILAS = datos["filas"]; int COLAS = datos["columnas"];
            int N = FILAS * COLAS;

            auto id = [COLAS](int y, int x) { return y * COLAS + x; };
            Eigen::MatrixXd A = Eigen::MatrixXd::Zero(N, N);

            int dy[8] = {-1,-1,-1, 0,0, 1,1,1};
            int dx[8] = {-1, 0, 1,-1,1,-1,0,1};
            
            double sigmaI = 80.0, sigmaX = 1.5;

            for (int y = 0; y < FILAS; ++y) {
                for (int x = 0; x < COLAS; ++x) {
                    int i = id(y, x);
                    for (int k = 0; k < 8; ++k) {
                        int yy = y + dy[k], xx = x + dx[k];
                        if (yy < 0 || yy >= FILAS || xx < 0 || xx >= COLAS) continue;
                        int j = id(yy, xx);
                        if (j <= i) continue;

                        double dI  = double(img[i]) - double(img[j]);
                        double dX2 = double(dx[k]*dx[k] + dy[k]*dy[k]);
                        double wt  = exp(-(dI*dI)/(2*sigmaI*sigmaI) - dX2/(2*sigmaX*sigmaX));
                        
                        if (wt < 1e-4) wt = 1e-4; 
                        A(i,j) = wt; A(j,i) = wt;
                    }
                }
            }

            Eigen::VectorXd d = A.rowwise().sum();
            Eigen::MatrixXd D = d.asDiagonal();
            Eigen::MatrixXd L = D - A;

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(L);
            if (solver.info() != Eigen::Success) {
                res.status = 500; res.set_content("{\"error\": \"Fallo\"}", "application/json"); return;
            }

            Eigen::VectorXd fiedler = solver.eigenvectors().col(1);

            int bordePos = 0, bordeNeg = 0;
            for(int i=0; i<N; i++) {
                int y = i / COLAS; int x = i % COLAS;
                if (y == 0 || y == FILAS-1 || x == 0 || x == COLAS-1) {
                    if (fiedler(i) >= 0.0) bordePos++; else bordeNeg++;
                }
            }
            bool positivoEsFondo = (bordePos > bordeNeg);

            vector<int> mascara(N);
            for(int i=0; i<N; i++) {
                bool esObjeto = false;
                if (fiedler(i) >= 0.0 && !positivoEsFondo) esObjeto = true;
                if (fiedler(i) < 0.0 && positivoEsFondo)  esObjeto = true;
                mascara[i] = esObjeto ? 1 : 0;
            }

            json respuesta;
            vector<double> autovalores;
            for(int i=0; i<5; i++) autovalores.push_back(solver.eigenvalues()(i));
            respuesta["autovalores"] = autovalores;
            respuesta["mascara"] = mascara;
            
            vector<double> fiedler_vec(N);
            for(int i=0; i<N; i++) fiedler_vec[i] = fiedler(i);
            respuesta["fiedler"] = fiedler_vec;

            json aristas = json::array();
            for (int i = 0; i < N; ++i) {
                for (int j = i + 1; j < N; ++j) {
                    if (A(i,j) > 0.01) aristas.push_back({i, j});
                }
            }
            respuesta["aristas"] = aristas;

            // ENVIAMOS LOS HEATMAPS COMPRIMIDOS (100x100)
            respuesta["vis_A"] = matrixToHeatmap(A, 100);
            respuesta["vis_D"] = matrixToHeatmap(D, 100);
            respuesta["vis_L"] = matrixToHeatmap(L, 100);

            respuesta["csv_A"] = matrixToCSV(A);
            respuesta["csv_D"] = matrixToCSV(D);
            respuesta["csv_L"] = matrixToCSV(L);

            res.set_content(respuesta.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400; res.set_content("{\"error\": \"Invalido\"}", "application/json");
        }
    });

    cout << "Servidor C++ escuchando en http://localhost:8080\n";
    svr.listen("localhost", 8080);
    return 0;
}