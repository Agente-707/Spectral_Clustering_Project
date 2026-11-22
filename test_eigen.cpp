#include <iostream>
#include <Eigen/Dense>

int main(){
    Eigen::Matrix2d L;

    L << 2.0, -1.0,
        -1.0, 2.0;
        
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(L);

    if(solver.info() != Eigen::Success){
        std::cerr << "Error al calcular autovalores/autovectores\n";
        return 1;
    }

    std::cout << "Autovalores:\n" << solver.eigenvalues() << "\n\n";
    std::cout << "Autovectores:\n" << solver.eigenvectors() << "\n";
    return 0;
}