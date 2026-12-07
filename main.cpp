#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <Eigen/Dense>
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <string>

using namespace std;

int main() {
    // Cargar imagen
    int w, h, canales;
    unsigned char* datos = stbi_load("dibujo.png", &w, &h, &canales, 1);

    if (!datos) {
        cerr << "Error: " << stbi_failure_reason() << "\n";
        return 1;
    }

    const int COLAS = w;
    const int FILAS = h;
    const int N     = FILAS * COLAS;

    cout << "Imagen detectada: " << COLAS << " x " << FILAS
         << "  ->  N = " << N << " nodos\n\n";

    vector<int> img(N);
    for (int i = 0; i < N; ++i) img[i] = datos[i];
    stbi_image_free(datos);

    // Construir matriz de adyacencia A
    auto id = [COLAS](int y, int x) { return y * COLAS + x; };
    vector<vector<double>> A(N, vector<double>(N, 0.0));

    int dy[8] = {-1,-1,-1, 0,0, 1,1,1};
    int dx[8] = {-1, 0, 1,-1,1,-1,0,1};
    double sigmaI = 100.0, sigmaX = 1.5;

    int numAristas = 0;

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
                double wt  = exp(-(dI*dI)/(2*sigmaI*sigmaI)
                                 - dX2/(2*sigmaX*sigmaX));
                if (wt < 1e-6) wt = 0.0;

                A[i][j] = wt;
                A[j][i] = wt;
                if (wt > 0.0) numAristas++;
            }
        }
    }

    // Construir matriz de grados D
    vector<double> grados(N, 0.0);
    vector<vector<double>> D(N, vector<double>(N, 0.0));

    for (int i = 0; i < N; ++i) {
        double suma = 0.0;
        for (int j = 0; j < N; ++j) suma += A[i][j];
        grados[i]  = suma;
        D[i][i]    = suma;
    }

    // Resumen en consola
    long long maxAristas = 1LL * N * (N - 1) / 2;

    cout << "=== Resumen del grafo ===\n";
    cout << "Nodos (N):            " << N << "\n";
    cout << "Aristas con peso > 0: " << numAristas << "\n";
    cout << "Aristas max posibles: " << maxAristas << "\n";
    cout << fixed << setprecision(2);
    cout << "Densidad:             "
         << (100.0 * numAristas / maxAristas) << " %\n\n";

    // Exportar matriz_A.csv
    ofstream csvA("matriz_A.csv");
    csvA << fixed << setprecision(4);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (j > 0) csvA << ",";
            csvA << A[i][j];
        }
        csvA << "\n";
    }
    csvA.close();

    // Exportar matriz_D.csv
    ofstream csvD("matriz_D.csv");
    csvD << fixed << setprecision(4);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (j > 0) csvD << ",";
            csvD << D[i][j];
        }
        csvD << "\n";
    }
    csvD.close();

    // Exportar grafo.dot (Graphviz)
    ofstream dot("grafo.dot");
    dot << "graph G {\n";
    dot << "  layout=neato;\n";
    dot << "  node [shape=box, style=filled, fontsize=8, "
           "width=0.35, height=0.35, penwidth=0.5];\n";

    for (int y = 0; y < FILAS; ++y) {
        for (int x = 0; x < COLAS; ++x) {
            int i   = id(y, x);
            int v   = img[i];
            int gris = (v * 100) / 255;
            string colorTexto = (v < 128) ? "white" : "black";
            dot << "  " << i
                << " [label=\"" << i << "\", fillcolor=\"gray" << gris << "\""
                << ", fontcolor=\"" << colorTexto << "\""
                << ", pos=\"" << x << "," << -y << "!\"];\n";
        }
    }
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j)
            if (A[i][j] > 0.05)
                dot << "  " << i << " -- " << j
                    << " [penwidth=" << (A[i][j] * 3.0) << "];\n";
    dot << "}\n";
    dot.close();

    //Construcción de la matriz Laplaciana(L)
    Eigen::MatrixXd A_eigen(N, N);
    Eigen::MatrixXd D_eigen(N, N);

    for(int i=0;i<N;i++){
        for(int j=0;j<N;j++){
            A_eigen(i,j) = A[i][j];
            D_eigen(i,j) = D[i][j];
        }
    }

    Eigen::MatrixXd L = D_eigen - A_eigen;

    // Exportar la matriz L
    ofstream csvL("matriz_L.csv");
    csvL << fixed << setprecision(4);
    for(int i=0;i<N;i++){
        for(int j=0;j<N;j++){
            if(j>0) csvL << ",";
            csvL << L(i,j);
        }
        csvL << "\n";
    }
    csvL.close();

    // Descomposicion espectral calculo del vector de Fiedler
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(L);
    if(solver.info() != Eigen::Success){
        cerr << "Error al calcular los autovalores y autovectores de L.\n";
        return 1;
    }

    double lambda2 = solver.eigenvalues()(1);
    Eigen::VectorXd fiedler = solver.eigenvectors().col(1);

    cout<<"<<< Analisis espectral >>>\n";
    cout<<setprecision(20);
    cout<<"lambda_1 (menor):  "<<solver.eigenvalues()(0) <<"\n"; // => primer autovalor (0)
    cout<<"lambda_2 (Fiedler): "<<lambda2<<"\n\n"; // => valor asociado al vector de Fiedler
    cout << "  Minimo: " << fiedler.minCoeff() << "\n";
    cout << "  Maximo: " << fiedler.maxCoeff() << "\n";

    ofstream csvFiedler("vector_fiedler.csv");
    csvFiedler<<"nodo,y,x,valor_fiedler,grupo\n";
    csvFiedler << fixed << setprecision(20);

    for(int i=0;i<N;i++){
        int y = i/COLAS;
        int x = i%COLAS;
        int grupo;

        if(fiedler(i) >= 0.0){
            grupo = 1;
        } else grupo = 2;

        csvFiedler << i << "," << y << "," << x << ","
                   << fiedler(i) << "," << grupo << "\n";
    }
    csvFiedler.close();

    // >>>> Clustering espectral en K grupos (probablemente no se use)
    const int K = 4;
    int kEfectivo = min(K, N - 1);

    Eigen::MatrixXd U(N, kEfectivo);
    for(int col = 0; col < kEfectivo; col++){
        U.col(col) = solver.eigenvectors().col(col + 1);
    }

    for(int i=0;i<N;i++){
        double norm = U.row(i).norm();
        if(norm > 1e-12){
            U.row(i) /= norm;
        }
    }

    // K-means simple sobre las filas de U
    vector<int> cluster(N, 0);
    Eigen::MatrixXd centroides(kEfectivo, kEfectivo);

    for(int c = 0; c< kEfectivo; c++){
        int idx = min(N - 1, (c*N)/kEfectivo);
        centroides.row(c) = U.row(idx);
    }

    const int maxIter = 50;
    for (int iter = 0; iter < maxIter; ++iter) {
        bool cambio = false;

        // Asignar cada nodo al centroide mas cercano
        for (int i = 0; i < N; ++i) {
            int mejorC = 0;
            double mejorDist = (U.row(i) - centroides.row(0)).squaredNorm();
            for (int c = 1; c < kEfectivo; ++c) {
                double dist = (U.row(i) - centroides.row(c)).squaredNorm();
                if (dist < mejorDist) {
                    mejorDist = dist;
                    mejorC = c;
                }
            }
            if (cluster[i] != mejorC) {
                cluster[i] = mejorC;
                cambio = true;
            }
        }

        // Recalcular centroides
        Eigen::MatrixXd suma(kEfectivo, kEfectivo);
        suma.setZero();
        vector<int> conteo(kEfectivo, 0);

        for (int i = 0; i < N; ++i) {
            suma.row(cluster[i]) += U.row(i);
            conteo[cluster[i]]++;
        }

        for (int c = 0; c < kEfectivo; ++c) {
            if (conteo[c] > 0) {
                centroides.row(c) = suma.row(c) / static_cast<double>(conteo[c]);
            }
        }

        if (!cambio) break;
    }

    // Exportar resultado multiclase a CSV
    ofstream csvK("grupos_espectrales.csv");
    csvK << "nodo,y,x,tono_img,grupo_k\n";
    for (int i = 0; i < N; ++i) {
        int y = i / COLAS;
        int x = i % COLAS;
        csvK << i << "," << y << "," << x << ","
             << img[i] << "," << (cluster[i] + 1) << "\n";
    }
    csvK.close();

    cout << "Archivos generados:\n";
    cout << "  matriz_A.csv   -> Matriz de adyacencia ponderada (" << N << "x" << N << ")\n";
    cout << "  matriz_D.csv   -> Matriz de grados diagonal   (" << N << "x" << N << ")\n";
    cout << "  matriz_L.csv   -> Matriz laplaciana    (" << N << "x" << N << ")\n";
    cout << "  grupos_espectrales.csv -> Segmentacion en " << kEfectivo << " grupos\n";
    cout << "  vector_fiedler.csv -> Vector de Fiedler y grupo asignado por nodo\n";
    cout << "  grafo.dot      -> Visualizacion en Graphviz (motor 'neato')\n";
    

    return 0;
}